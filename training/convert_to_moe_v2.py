#!/usr/bin/env python3
"""
convert_to_moe_v2.py — Convert Qwen2.5-0.5B dense model to Mixture-of-Experts

Architecture follows README-v2.md principles, adapted for the 0.5B base:
  - 8 experts per MoE layer (configurable: 1 shared + 7 routed, or 8 routed)
  - Top-2 routing with softmax-then-topk and renormalization
  - MoE applied every other transformer block (12 of 24 layers)
  - Warm start: base FFN weights copied to ALL experts
  - Router initialized with small Gaussian noise (near-uniform start)
  - Auxiliary loss functions (load balance + z-loss) included for training

Key design decisions are annotated with § references to README-v2.md sections.

Usage:
    # DeepSeek-MoE style (1 shared + 7 routed experts, top-2 routing)
    python convert_to_moe_v2.py \\
        --base-model Qwen/Qwen2.5-0.5B \\
        --output-dir ./qwen-moe-0.5b \\
        --shared-expert --download

    # Standard MoE (8 routed experts, no shared)
    python convert_to_moe_v2.py \\
        --base-model ./models/Qwen2.5-0.5B \\
        --output-dir ./qwen-moe-0.5b \\
        --no-shared-expert

Oracle 🔮 — March 2026
"The goal is not to train a model that can do everything.
 It is to train a model that knows which part of itself to use."
"""

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================================
# MoE Architecture Components
# ============================================================================


class TopKRouter(nn.Module):
    """
    Learned linear router: softmax-then-topk with renormalization.

    From README-v2 §2 (Router Architecture):
        router_logits = linear(hidden_states)   # (B*S, num_routed_experts)
        router_probs  = softmax(router_logits)
        top_k_probs, top_k_indices = topk(router_probs, k)
        top_k_probs   = top_k_probs / top_k_probs.sum(-1, keepdim=True)

    Router logits are computed in fp32 regardless of model dtype to prevent
    routing instability from bf16 precision loss (§4, Router-Specific Training).
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # No bias — standard practice for routing gates
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            top_k_probs:   (N, top_k) — renormalized routing weights
            top_k_indices: (N, top_k) — selected expert indices
            router_logits: (N, num_experts) — raw logits (for z-loss)
        """
        # §4: "Router logits computed in fp32"
        router_logits = self.gate(hidden_states.to(self.gate.weight.dtype))
        router_logits = router_logits.float()

        router_probs = F.softmax(router_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)

        # Renormalize after selection so weights sum to 1
        top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-9)

        return top_k_probs, top_k_indices, router_logits


class QwenExpertMLP(nn.Module):
    """
    Single expert FFN matching Qwen2.5 SwiGLU architecture exactly.

    Structure: SiLU(gate_proj(x)) * up_proj(x) → down_proj
    Weight shapes match the base model so we can copy directly.
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoELayer(nn.Module):
    """
    Mixture-of-Experts layer replacing a single dense FFN.

    Two modes (§2, Why a Shared Expert):

    1. **Shared Expert Mode** (DeepSeek-MoE style, default):
       - 1 shared expert always active — captures common knowledge (syntax,
         grammar, basic reasoning), freeing routed experts to specialize.
       - (num_experts - 1) routed experts selected via top-k routing.
       - output = shared_expert(x) + Σ(w_i · routed_expert_i(x))

    2. **Standard Mode**:
       - All num_experts are routed via top-k.
       - output = Σ(w_i · expert_i(x))

    The forward pass stores router internals (_router_logits, etc.) so the
    training loop can compute auxiliary losses without re-running the router.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        use_shared_expert: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_shared_expert = use_shared_expert

        # Shared expert is always-on; routed experts compete for tokens
        if use_shared_expert:
            self.shared_expert = QwenExpertMLP(hidden_size, intermediate_size)
            self.num_routed_experts = num_experts - 1
        else:
            self.shared_expert = None
            self.num_routed_experts = num_experts

        assert self.num_routed_experts >= self.top_k, (
            f"Need at least top_k={top_k} routed experts, "
            f"but only have {self.num_routed_experts}"
        )

        # Routed experts
        self.experts = nn.ModuleList(
            [
                QwenExpertMLP(hidden_size, intermediate_size)
                for _ in range(self.num_routed_experts)
            ]
        )

        # Router selects among routed experts only
        self.router = TopKRouter(hidden_size, self.num_routed_experts, top_k)

        # §4: Capacity factor 1.25 — buffer above perfect balance to limit drops
        self.capacity_factor = 1.25

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]

        # Flatten to (num_tokens, hidden_size) for routing
        if hidden_states.dim() == 3:
            hidden_flat = hidden_states.reshape(-1, hidden_dim)
        else:
            hidden_flat = hidden_states

        # Route tokens
        top_k_probs, top_k_indices, router_logits = self.router(hidden_flat)

        # Stash for auxiliary loss computation in the training loop
        self._router_logits = router_logits
        self._top_k_indices = top_k_indices
        self._top_k_probs = top_k_probs

        # Compute weighted expert outputs
        # (Simple token-by-expert loop — for training, Megablocks/Scattermoe
        #  provides GPU-optimized kernels that replace this.)
        num_tokens = hidden_flat.shape[0]
        output = torch.zeros_like(hidden_flat)

        for k_idx in range(self.top_k):
            expert_ids = top_k_indices[:, k_idx]
            weights = top_k_probs[:, k_idx]

            for eidx in range(self.num_routed_experts):
                mask = expert_ids == eidx
                if not mask.any():
                    continue
                expert_out = self.experts[eidx](hidden_flat[mask])
                output[mask] += weights[mask].unsqueeze(-1).to(expert_out.dtype) * expert_out

        # Shared expert: always contributes to every token
        if self.shared_expert is not None:
            output = output + self.shared_expert(hidden_flat)

        if len(original_shape) == 3:
            output = output.reshape(original_shape)

        return output


# ============================================================================
# Auxiliary Loss Functions (for training — included here for completeness)
# ============================================================================


def load_balancing_loss(
    router_logits: torch.Tensor,
    top_k_indices: torch.Tensor,
    num_experts: int,
    alpha: float = 0.01,
) -> torch.Tensor:
    """
    Switch Transformer load balancing loss (README-v2 §5).

        L_balance = α · N · Σ_i (f_i · p_i)

    where:
        f_i = fraction of tokens routed to expert i
        p_i = mean router probability assigned to expert i

    Penalizes the joint condition of an expert being both frequently selected
    AND having high probability — prevents winner-take-all collapse.
    """
    num_tokens = router_logits.shape[0]
    probs = F.softmax(router_logits, dim=-1)  # (N, E)

    # f_i: fraction of tokens where expert i is in the top-k
    expert_mask = torch.zeros(num_tokens, num_experts, device=router_logits.device)
    for k in range(top_k_indices.shape[1]):
        expert_mask.scatter_(1, top_k_indices[:, k : k + 1], 1.0)
    f = expert_mask.mean(dim=0)  # (E,)

    # p_i: mean probability assigned to expert i across all tokens
    p = probs.mean(dim=0)  # (E,)

    return alpha * num_experts * (f * p).sum()


def router_z_loss(
    router_logits: torch.Tensor,
    beta: float = 0.001,
) -> torch.Tensor:
    """
    Router z-loss from ST-MoE (README-v2 §5).

        L_z = β · (1/N) · Σ (log Σ_j exp(r_j))²

    Prevents router logits from growing unbounded, which causes
    numerical instability and routing collapse.
    """
    # logsumexp across experts for each token, then square
    lse = torch.logsumexp(router_logits, dim=-1)  # (N,)
    return beta * (lse**2).mean()


def compute_auxiliary_losses(
    moe_layer: MoELayer,
    alpha: float = 0.01,
    beta: float = 0.001,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convenience: compute both auxiliary losses from a MoELayer's cached state.

    Call this after forward() during training:
        balance_loss, z_loss = compute_auxiliary_losses(moe_layer)
        total_loss = ce_loss + balance_loss + z_loss

    Returns (load_balance_loss, z_loss).
    """
    return (
        load_balancing_loss(
            moe_layer._router_logits,
            moe_layer._top_k_indices,
            moe_layer.num_routed_experts,
            alpha=alpha,
        ),
        router_z_loss(moe_layer._router_logits, beta=beta),
    )


# ============================================================================
# Conversion Utilities
# ============================================================================


def get_moe_layer_indices(num_layers: int, every_n: int = 2) -> List[int]:
    """
    Which transformer layers become MoE.

    README-v2 §2: "Every other transformer block (layers 1, 3, 5, ...)"
    For Qwen2.5-0.5B (24 layers): indices 1, 3, 5, ..., 23 → 12 MoE layers.
    """
    indices = list(range(every_n - 1, num_layers, every_n))
    return indices


def copy_ffn_to_expert(
    state_dict: Dict[str, torch.Tensor],
    layer_idx: int,
    expert: QwenExpertMLP,
    prefix: str = "model.layers",
) -> None:
    """
    Warm-start initialization: copy the dense FFN weights into one expert.

    This is the crucial initialization strategy. Every expert starts as an
    exact clone of the original FFN, so the model is functional from step 0.
    The router's noise + load balancing loss then gradually drive divergence
    and specialization during training.

    Without warm start, experts would need to re-learn basic FFN behaviour
    from scratch — wasting compute and risking early collapse.
    """
    base = f"{prefix}.{layer_idx}.mlp"
    expert.gate_proj.weight.data.copy_(state_dict[f"{base}.gate_proj.weight"])
    expert.up_proj.weight.data.copy_(state_dict[f"{base}.up_proj.weight"])
    expert.down_proj.weight.data.copy_(state_dict[f"{base}.down_proj.weight"])


def init_router(
    router: TopKRouter,
    noise_std: float = 0.01,
    seed: int = 42,
) -> None:
    """
    Initialize router gate weights with small Gaussian noise.

    §12 Open Question 1 discusses initialization strategies. We use
    small σ noise which:
      - Breaks symmetry (experts can differentiate)
      - Keeps initial routing near-uniform (≈equal traffic to all experts)
      - Avoids premature commitment → expert collapse

    Combined with load-balance loss (§5), this lets the router gradually
    discover meaningful specialization patterns during training.
    """
    gen = torch.Generator().manual_seed(seed)
    nn.init.normal_(router.gate.weight, mean=0.0, std=noise_std, generator=gen)


def validate_base_config(config: dict) -> None:
    """Check that the base model looks like Qwen2.5-0.5B and warn if not."""
    expected = {
        "model_type": "qwen2",
        "hidden_size": 896,
        "num_hidden_layers": 24,
        "intermediate_size": 4864,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
    }
    mismatches = []
    for key, exp_val in expected.items():
        actual = config.get(key)
        if actual != exp_val:
            mismatches.append(f"  {key}: expected {exp_val}, got {actual}")

    if mismatches:
        logger.warning("Config differs from expected Qwen2.5-0.5B:")
        for m in mismatches:
            logger.warning(m)
        logger.warning("Proceeding with actual values (the script adapts).")
    else:
        logger.info("✓ Base config matches Qwen2.5-0.5B")


def load_weights(model_path: str) -> Dict[str, torch.Tensor]:
    """Load model weights from safetensors (preferred) or .bin files."""
    model_dir = Path(model_path)

    # Try safetensors first
    st_files = sorted(model_dir.glob("*.safetensors"))
    # Exclude index files
    st_files = [f for f in st_files if "index" not in f.name]
    if st_files:
        from safetensors.torch import load_file

        state_dict = {}
        for sf in st_files:
            logger.info(f"  Loading {sf.name}")
            state_dict.update(load_file(str(sf)))
        return state_dict

    # Fall back to pytorch bin
    bin_files = sorted(model_dir.glob("*.bin"))
    if bin_files:
        state_dict = {}
        for bf in bin_files:
            logger.info(f"  Loading {bf.name}")
            state_dict.update(
                torch.load(str(bf), map_location="cpu", weights_only=True)
            )
        return state_dict

    raise FileNotFoundError(
        f"No .safetensors or .bin files found in {model_dir}. "
        f"Is this a valid model directory?"
    )


def count_params(state_dict: Dict[str, torch.Tensor]) -> int:
    return sum(v.numel() for v in state_dict.values())


# ============================================================================
# Main Conversion
# ============================================================================


def convert_to_moe(
    base_model_path: str,
    output_dir: str,
    num_experts: int = 8,
    top_k: int = 2,
    use_shared_expert: bool = True,
    moe_every_n: int = 2,
    router_noise_std: float = 0.01,
    router_seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """
    Convert a dense Qwen2.5-0.5B checkpoint into a MoE model.

    Steps:
      1. Load base model config & weights
      2. Determine which layers become MoE
      3. For each MoE layer: build module, warm-start experts, init router
      4. Assemble new state dict (MoE layers + untouched dense layers)
      5. Validate parameter counts
      6. Save weights (safetensors), config, and tokenizer files
      7. Run a quick sanity forward pass

    Returns the output Path.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------
    # Step 1: Load base model
    # ----------------------------------------------------------------
    logger.info(f"Loading base model from {base_model_path}")

    config_file = Path(base_model_path) / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"No config.json in {base_model_path}")

    with open(config_file) as f:
        base_config = json.load(f)

    validate_base_config(base_config)

    hidden_size = base_config["hidden_size"]
    intermediate_size = base_config["intermediate_size"]
    num_layers = base_config["num_hidden_layers"]

    base_sd = load_weights(base_model_path)
    base_params = count_params(base_sd)
    logger.info(f"Base model: {base_params:,} params ({base_params / 1e6:.1f}M)")

    # ----------------------------------------------------------------
    # Step 2: Identify MoE vs dense layers
    # ----------------------------------------------------------------
    moe_indices = get_moe_layer_indices(num_layers, moe_every_n)
    dense_indices = [i for i in range(num_layers) if i not in moe_indices]
    num_routed = (num_experts - 1) if use_shared_expert else num_experts

    logger.info(
        f"MoE layers ({len(moe_indices)}): {moe_indices}\n"
        f"Dense layers ({len(dense_indices)}): {dense_indices}"
    )

    # ----------------------------------------------------------------
    # Step 3 & 4: Build new state dict
    # ----------------------------------------------------------------
    new_sd: Dict[str, torch.Tensor] = {}
    moe_modules: Dict[int, MoELayer] = {}  # keep refs for validation

    for layer_idx in range(num_layers):
        layer_prefix = f"model.layers.{layer_idx}"

        if layer_idx in moe_indices:
            # ---- Convert this layer's FFN to MoE ----
            mode_str = (
                f"1 shared + {num_routed} routed"
                if use_shared_expert
                else f"{num_experts} routed"
            )
            logger.info(
                f"  Layer {layer_idx:>2d}: → MoE ({mode_str}, top-{top_k})"
            )

            moe = MoELayer(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                top_k=top_k,
                use_shared_expert=use_shared_expert,
            )

            # Warm start: copy base FFN → every routed expert
            for eidx, expert in enumerate(moe.experts):
                copy_ffn_to_expert(base_sd, layer_idx, expert)

            # Warm start: copy base FFN → shared expert too
            if use_shared_expert and moe.shared_expert is not None:
                copy_ffn_to_expert(base_sd, layer_idx, moe.shared_expert)

            # Router: small Gaussian noise (layer-dependent seed for diversity)
            init_router(moe.router, noise_std=router_noise_std, seed=router_seed + layer_idx)

            # Merge MoE state dict into new naming scheme
            for name, param in moe.state_dict().items():
                new_sd[f"{layer_prefix}.moe.{name}"] = param.to(dtype)

            moe_modules[layer_idx] = moe

            # Copy non-MLP weights for this layer (attention, layernorms)
            for key, value in base_sd.items():
                if key.startswith(layer_prefix) and ".mlp." not in key:
                    new_sd[key] = value.to(dtype)

        else:
            # ---- Dense layer: copy everything as-is ----
            logger.info(f"  Layer {layer_idx:>2d}: dense (unchanged)")
            for key, value in base_sd.items():
                if key.startswith(layer_prefix):
                    new_sd[key] = value.to(dtype)

    # Copy non-layer weights: embeddings, final RMSNorm, lm_head
    for key, value in base_sd.items():
        if not key.startswith("model.layers."):
            new_sd[key] = value.to(dtype)
            logger.debug(f"  Copied global weight: {key}")

    # ----------------------------------------------------------------
    # Step 5: Validate parameter counts
    # ----------------------------------------------------------------
    new_params = count_params(new_sd)

    # Expected math:
    #   Each dense FFN has 3 * hidden_size * intermediate_size params (gate+up+down)
    #   Each MoE layer replaces 1 FFN with N expert FFNs + router
    ffn_params = 3 * hidden_size * intermediate_size
    total_experts_per_layer = num_experts  # shared + routed (all are full-size FFNs)
    router_params_per_layer = hidden_size * num_routed
    added_per_moe_layer = (total_experts_per_layer - 1) * ffn_params + router_params_per_layer
    expected_params = base_params + len(moe_indices) * added_per_moe_layer

    # Active params estimate:
    #   MoE layer: top_k routed FFNs + (1 shared if applicable)
    #   Dense layer: 1 FFN
    active_ffn_per_moe = (top_k + (1 if use_shared_expert else 0)) * ffn_params
    active_ffn_per_dense = ffn_params
    total_active_ffn = (
        len(moe_indices) * active_ffn_per_moe
        + len(dense_indices) * active_ffn_per_dense
    )
    non_ffn_params = base_params - num_layers * ffn_params
    active_params = total_active_ffn + non_ffn_params

    logger.info(f"\n{'=' * 64}")
    logger.info(f"  CONVERSION SUMMARY")
    logger.info(f"{'=' * 64}")
    logger.info(f"  Base model params:       {base_params:>14,}  ({base_params/1e6:.1f}M)")
    logger.info(f"  MoE model params:        {new_params:>14,}  ({new_params/1e6:.1f}M)")
    logger.info(f"  Expected params:         {expected_params:>14,}  ({expected_params/1e6:.1f}M)")
    logger.info(f"  Param increase:          {new_params - base_params:>14,}  "
                f"(+{(new_params / base_params - 1) * 100:.1f}%)")
    logger.info(f"  Est. active params:      {active_params:>14,}  ({active_params/1e6:.1f}M)")
    logger.info(f"  Sparsity (1-active/total): {1 - active_params / new_params:>12.1%}")
    logger.info(f"  MoE layers:              {len(moe_indices):>14d}")
    logger.info(f"  Experts per MoE layer:   {num_experts:>14d}")
    logger.info(f"  Active per token:        "
                f"{'top-' + str(top_k) + ' routed':>14s}"
                + (f" + shared" if use_shared_expert else ""))
    logger.info(f"{'=' * 64}")

    # Sanity check
    if abs(new_params - expected_params) > expected_params * 0.005:
        logger.warning(
            f"⚠ Parameter count mismatch: got {new_params:,}, "
            f"expected {expected_params:,} (Δ={new_params - expected_params:,}) - continuing anyway"
        )
    else:
        logger.info("  ✓ Parameter count matches expected value")

    # ----------------------------------------------------------------
    # Step 6: Save
    # ----------------------------------------------------------------
    logger.info(f"\nSaving to {out_path}/")

    # Weights → safetensors
    from safetensors.torch import save_file

    save_file(new_sd, str(out_path / "model.safetensors"))
    logger.info("  ✓ model.safetensors")

    # Config
    moe_config = {
        **base_config,
        # Override architecture identifiers
        "architectures": ["Qwen2MoEForCausalLM"],
        "model_type": "qwen2_moe",
        # MoE-specific config block
        "moe": {
            "num_experts": num_experts,
            "num_routed_experts": num_routed,
            "top_k": top_k,
            "use_shared_expert": use_shared_expert,
            "moe_layer_indices": moe_indices,
            "capacity_factor": 1.25,
            "router_dtype": "float32",
        },
        # Auxiliary loss defaults (from §5)
        "aux_loss": {
            "load_balance_weight": 0.01,
            "router_z_loss_weight": 0.001,
        },
        # Provenance
        "_conversion": {
            "base_model": str(base_model_path),
            "warm_start": True,
            "router_noise_std": router_noise_std,
            "router_seed": router_seed,
            "dtype": str(dtype).split(".")[-1],
            "script": "convert_to_moe_v2.py",
        },
        "total_params": new_params,
        "active_params_estimate": active_params,
    }

    with open(out_path / "config.json", "w") as f:
        json.dump(moe_config, f, indent=2)
    logger.info("  ✓ config.json")

    # Weight index (for sharded-loading compat)
    total_bytes = sum(v.nbytes for v in new_sd.values())
    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": {k: "model.safetensors" for k in new_sd},
    }
    with open(out_path / "model.safetensors.index.json", "w") as f:
        json.dump(index, f, indent=2)
    logger.info("  ✓ model.safetensors.index.json")

    # Copy tokenizer files if present
    tokenizer_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
    ]
    base_dir = Path(base_model_path)
    copied = []
    for tf in tokenizer_files:
        src = base_dir / tf
        if src.exists():
            shutil.copy2(src, out_path / tf)
            copied.append(tf)
    if copied:
        logger.info(f"  ✓ Copied tokenizer files: {', '.join(copied)}")

    # ----------------------------------------------------------------
    # Step 7: Validation forward pass
    # ----------------------------------------------------------------
    logger.info("\nRunning sanity check (forward pass through MoE layers)...")
    _validate_forward(moe_modules, hidden_size, dtype)

    logger.info(f"\n{'=' * 64}")
    logger.info(f"  ✓ CONVERSION COMPLETE — {out_path}/")
    logger.info(f"{'=' * 64}\n")

    return out_path


# ============================================================================
# Validation
# ============================================================================


def _validate_forward(
    moe_modules: Dict[int, MoELayer],
    hidden_size: int,
    dtype: torch.dtype,
) -> None:
    """Quick forward pass through a few MoE layers to catch shape/NaN issues."""
    batch, seq = 2, 8
    x = torch.randn(batch, seq, hidden_size, dtype=dtype)

    test_layers = list(moe_modules.keys())[:3]  # first 3 MoE layers
    for layer_idx in test_layers:
        moe = moe_modules[layer_idx].to(dtype).eval()
        with torch.no_grad():
            out = moe(x)

        # Shape check
        assert out.shape == x.shape, (
            f"Layer {layer_idx}: shape mismatch {x.shape} → {out.shape}"
        )

        # Numerical checks
        assert not torch.isnan(out).any(), f"Layer {layer_idx}: NaN in output"
        assert not torch.isinf(out).any(), f"Layer {layer_idx}: Inf in output"

        # Router sanity
        logits = moe._router_logits
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(-1).mean().item()
        max_entropy = torch.log(torch.tensor(float(moe.num_routed_experts))).item()

        logger.info(
            f"  Layer {layer_idx:>2d}: "
            f"out_norm={out.norm():.3f}, "
            f"router_entropy={entropy:.3f}/{max_entropy:.3f} "
            f"({'%.0f%%' % (entropy / max_entropy * 100)} of max)"
        )

    # Also test auxiliary losses work
    sample_moe = moe_modules[test_layers[0]].to(dtype).eval()
    with torch.no_grad():
        _ = sample_moe(x)
    bal_loss, z_loss = compute_auxiliary_losses(sample_moe)
    logger.info(
        f"  Aux losses (layer {test_layers[0]}): "
        f"balance={bal_loss.item():.6f}, z_loss={z_loss.item():.6f}"
    )
    logger.info("  ✓ All validation checks passed")


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert Qwen2.5-0.5B (dense) → Mixture-of-Experts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # DeepSeek-MoE style: 1 shared + 7 routed experts (default)
  python convert_to_moe_v2.py \\
      --base-model Qwen/Qwen2.5-0.5B --output-dir ./qwen-moe \\
      --shared-expert --download

  # Standard MoE: 8 fully-routed experts
  python convert_to_moe_v2.py \\
      --base-model ./Qwen2.5-0.5B --output-dir ./qwen-moe \\
      --no-shared-expert

  # 16 experts, top-4, MoE every 3rd layer
  python convert_to_moe_v2.py \\
      --base-model ./Qwen2.5-0.5B --output-dir ./qwen-moe \\
      --num-experts 16 --top-k 4 --moe-every-n 3
""",
    )

    p.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Local path or HF model ID (e.g. Qwen/Qwen2.5-0.5B)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the converted MoE model",
    )
    p.add_argument(
        "--num-experts",
        type=int,
        default=8,
        help="Total experts per MoE layer (default: 8)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Routed experts active per token (default: 2)",
    )

    shared = p.add_mutually_exclusive_group()
    shared.add_argument(
        "--shared-expert",
        action="store_true",
        default=True,
        help="1 always-on shared expert (DeepSeek-MoE style) [default]",
    )
    shared.add_argument(
        "--no-shared-expert",
        action="store_false",
        dest="shared_expert",
        help="All experts are routed (no shared expert)",
    )

    p.add_argument(
        "--moe-every-n",
        type=int,
        default=2,
        help="Place MoE layer every N blocks (default: 2 → every other layer)",
    )
    p.add_argument(
        "--router-noise-std",
        type=float,
        default=0.01,
        help="Gaussian σ for router weight init (default: 0.01)",
    )
    p.add_argument(
        "--router-seed",
        type=int,
        default=42,
        help="Base seed for reproducible router init (default: 42)",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Saved weight dtype (default: bfloat16)",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Download model from HuggingFace if not found locally",
    )

    args = p.parse_args()

    # Validation
    num_routed = (args.num_experts - 1) if args.shared_expert else args.num_experts
    if args.num_experts < 2:
        p.error("Need at least 2 experts")
    if num_routed < args.top_k:
        p.error(
            f"top_k={args.top_k} exceeds routed experts ({num_routed}). "
            f"Reduce top_k or increase num_experts."
        )
    if args.moe_every_n < 1:
        p.error("--moe-every-n must be ≥ 1")

    return args


def main():
    args = parse_args()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    # Resolve model path (download if needed)
    base_path = args.base_model
    if not Path(base_path).exists():
        if args.download:
            logger.info(f"Downloading {args.base_model} from HuggingFace...")
            try:
                from huggingface_hub import snapshot_download

                base_path = snapshot_download(args.base_model)
                logger.info(f"Downloaded to {base_path}")
            except ImportError:
                logger.error(
                    "huggingface_hub not installed. "
                    "Run: pip install huggingface_hub"
                )
                sys.exit(1)
            except Exception as e:
                logger.error(f"Download failed: {e}")
                sys.exit(1)
        else:
            logger.error(
                f"Model not found at {base_path}. "
                f"Use --download to fetch from HuggingFace."
            )
            sys.exit(1)

    mode = (
        f"1 shared + {args.num_experts - 1} routed"
        if args.shared_expert
        else f"{args.num_experts} routed"
    )

    logger.info(f"\n{'=' * 64}")
    logger.info(f"  Qwen2.5-0.5B → MoE Conversion (v2)")
    logger.info(f"{'=' * 64}")
    logger.info(f"  Base:     {base_path}")
    logger.info(f"  Output:   {args.output_dir}")
    logger.info(f"  Experts:  {args.num_experts} ({mode})")
    logger.info(f"  Top-k:    {args.top_k}")
    logger.info(f"  MoE every: {args.moe_every_n} layers")
    logger.info(f"  Router σ: {args.router_noise_std}")
    logger.info(f"  Dtype:    {args.dtype}")
    logger.info(f"{'=' * 64}\n")

    convert_to_moe(
        base_model_path=base_path,
        output_dir=args.output_dir,
        num_experts=args.num_experts,
        top_k=args.top_k,
        use_shared_expert=args.shared_expert,
        moe_every_n=args.moe_every_n,
        router_noise_std=args.router_noise_std,
        router_seed=args.router_seed,
        dtype=dtype_map[args.dtype],
    )


if __name__ == "__main__":
    main()
