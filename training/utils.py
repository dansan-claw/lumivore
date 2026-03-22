#!/usr/bin/env python3
"""
utils.py — Shared utilities for MoE training pipeline

Provides:
  - Color logging with VRAM-aware formatting
  - ROCm compatibility checks (GPU detection, bf16 support)
  - Memory profiling helpers
  - Expert usage tracking across training
  - Model loading (rebuild MoE from convert_to_moe_v2.py output)
  - Dataset loading (Alpaca format, JSONL)
  - Checkpoint saving/loading
  - Auxiliary loss computation

All training scripts import from here. Keep this file self-contained
except for the MoE components from convert_to_moe_v2.py.

Oracle 🔮 — March 2026
"Depth before speed, truth before comfort."
"""

import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Color Logging
# ============================================================================

# ANSI escape codes
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_CYAN = "\033[96m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


class ColorFormatter(logging.Formatter):
    """Logging formatter that adds color based on level."""

    FORMATS = {
        logging.DEBUG: f"{_CYAN}%(asctime)s [DEBUG] %(message)s{_RESET}",
        logging.INFO: f"{_GREEN}%(asctime)s [INFO] %(message)s{_RESET}",
        logging.WARNING: f"{_YELLOW}%(asctime)s [WARN] %(message)s{_RESET}",
        logging.ERROR: f"{_RED}%(asctime)s [ERROR] %(message)s{_RESET}",
        logging.CRITICAL: f"{_RED}{_BOLD}%(asctime)s [CRIT] %(message)s{_RESET}",
    }

    def format(self, record):
        fmt = self.FORMATS.get(record.levelno, self.FORMATS[logging.INFO])
        formatter = logging.Formatter(fmt, datefmt="%H:%M:%S")
        return formatter.format(record)


def setup_logging(name: str = "moe-train", level: int = logging.INFO) -> logging.Logger:
    """Create a color-formatted logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(ColorFormatter())
        logger.addHandler(handler)

    # Prevent duplicate messages from parent loggers
    logger.propagate = False
    return logger


# Module-level logger
log = setup_logging("moe-utils")


# ============================================================================
# ROCm Compatibility Checks
# ============================================================================


def check_rocm() -> Dict[str, Any]:
    """
    Verify ROCm/CUDA is available and return GPU info.

    Returns dict with keys: available, device_name, vram_total_gb, hip_version,
    pytorch_version, bf16_supported.
    """
    info = {
        "available": False,
        "device_name": "N/A",
        "vram_total_gb": 0.0,
        "hip_version": "N/A",
        "pytorch_version": torch.__version__,
        "bf16_supported": False,
    }

    if not torch.cuda.is_available():
        log.error("No CUDA/ROCm device found. Training requires a GPU.")
        log.error("  Check: ROCm 6.x installed? PyTorch built with ROCm support?")
        log.error("  Verify: python -c \"import torch; print(torch.cuda.is_available())\"")
        return info

    info["available"] = True
    info["device_name"] = torch.cuda.get_device_name(0)
    info["vram_total_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    # HIP version (ROCm)
    hip_ver = getattr(torch.version, "hip", None)
    info["hip_version"] = hip_ver if hip_ver else "N/A (CUDA)"

    # bf16 support check
    try:
        x = torch.randn(4, 4, dtype=torch.bfloat16, device="cuda")
        y = torch.matmul(x, x.T)
        info["bf16_supported"] = not torch.isnan(y).any().item()
    except Exception:
        info["bf16_supported"] = False

    return info


def print_gpu_info(info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Print GPU info and return the info dict."""
    if info is None:
        info = check_rocm()

    log.info("=" * 60)
    log.info("  GPU Configuration")
    log.info("=" * 60)

    if not info["available"]:
        log.error("  No GPU available!")
        return info

    log.info(f"  Device:      {info['device_name']}")
    log.info(f"  VRAM:        {info['vram_total_gb']:.1f} GB")
    log.info(f"  ROCm/HIP:    {info['hip_version']}")
    log.info(f"  PyTorch:     {info['pytorch_version']}")
    bf16_status = "✓ supported" if info["bf16_supported"] else "✗ NOT supported"
    log.info(f"  bf16:        {bf16_status}")
    log.info("=" * 60)

    if not info["bf16_supported"]:
        log.warning("bf16 not available. Training will use fp32 (slower, more VRAM).")
        log.warning("  RDNA 3 (gfx1100/1101/1102) should support bf16 with ROCm 6.x.")
        log.warning("  Check your ROCm installation.")

    return info


# ============================================================================
# Memory Profiling
# ============================================================================


def get_vram_usage() -> Dict[str, float]:
    """
    Get current VRAM usage in GB.

    Returns dict with: allocated, reserved, total, free, utilization_pct.
    """
    if not torch.cuda.is_available():
        return {"allocated": 0, "reserved": 0, "total": 0, "free": 0, "utilization_pct": 0}

    allocated = torch.cuda.memory_allocated(0) / (1024**3)
    reserved = torch.cuda.memory_reserved(0) / (1024**3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    free = total - allocated

    return {
        "allocated": round(allocated, 2),
        "reserved": round(reserved, 2),
        "total": round(total, 2),
        "free": round(free, 2),
        "utilization_pct": round(allocated / total * 100, 1),
    }


def log_vram(prefix: str = "") -> Dict[str, float]:
    """Log current VRAM usage and return the stats."""
    stats = get_vram_usage()
    tag = f"[{prefix}] " if prefix else ""
    log.info(
        f"{tag}VRAM: {stats['allocated']:.2f}/{stats['total']:.1f} GB "
        f"({stats['utilization_pct']:.1f}%) | "
        f"Free: {stats['free']:.2f} GB"
    )
    return stats


def peak_vram_gb() -> float:
    """Get peak VRAM allocated since last reset."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated(0) / (1024**3)


def reset_peak_vram():
    """Reset peak VRAM tracking."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)


# ============================================================================
# Expert Usage Tracking
# ============================================================================


class ExpertUsageTracker:
    """
    Track expert routing statistics across training.

    Monitors:
    - Per-expert token fractions (should be ~uniform for healthy routing)
    - Router entropy (higher = more uniform = healthier)
    - Expert collapse detection (any expert < 3% → dying)
    - Expert dominance detection (any expert > 30% → winner-take-all)
    """

    def __init__(self, num_moe_layers: int, num_routed_experts: int):
        self.num_moe_layers = num_moe_layers
        self.num_routed_experts = num_routed_experts

        # Running counts: [moe_layer_idx][expert_idx] → token count
        self.expert_counts = defaultdict(lambda: torch.zeros(num_routed_experts))
        self.total_tokens = defaultdict(int)
        self.entropy_history = []
        self._step_buffer = defaultdict(list)  # buffer for per-step aggregation

    def update(self, moe_layer_idx: int, top_k_indices: torch.Tensor):
        """
        Record expert selections from a forward pass.

        Args:
            moe_layer_idx: Which MoE layer (0-indexed among MoE layers)
            top_k_indices: (num_tokens, top_k) tensor of selected expert indices
        """
        indices = top_k_indices.detach().cpu()
        num_tokens = indices.shape[0]
        self.total_tokens[moe_layer_idx] += num_tokens

        for k in range(indices.shape[1]):
            for eidx in range(self.num_routed_experts):
                count = (indices[:, k] == eidx).sum().item()
                self.expert_counts[moe_layer_idx][eidx] += count

    def get_fractions(self, moe_layer_idx: int) -> torch.Tensor:
        """Get per-expert token fraction for a MoE layer."""
        total = self.total_tokens[moe_layer_idx]
        if total == 0:
            return torch.zeros(self.num_routed_experts)
        return self.expert_counts[moe_layer_idx] / total

    def get_entropy(self, moe_layer_idx: int) -> float:
        """Compute routing entropy for a MoE layer (higher = more uniform)."""
        fracs = self.get_fractions(moe_layer_idx)
        fracs = fracs.clamp(min=1e-10)
        entropy = -(fracs * fracs.log()).sum().item()
        max_entropy = torch.log(torch.tensor(float(self.num_routed_experts))).item()
        return entropy / max_entropy  # normalized: 1.0 = perfectly uniform

    def check_health(self) -> List[str]:
        """
        Check for expert collapse or dominance.

        Returns list of warning messages (empty = healthy).
        """
        warnings = []
        for layer_idx in range(self.num_moe_layers):
            fracs = self.get_fractions(layer_idx)
            if fracs.sum() == 0:
                continue

            for eidx in range(self.num_routed_experts):
                frac = fracs[eidx].item()
                if frac < 0.03:  # <3% → expert is dying
                    warnings.append(
                        f"MoE layer {layer_idx}, expert {eidx}: "
                        f"only {frac*100:.1f}% of tokens (COLLAPSING)"
                    )
                elif frac > 0.30:  # >30% → winner-take-all
                    warnings.append(
                        f"MoE layer {layer_idx}, expert {eidx}: "
                        f"{frac*100:.1f}% of tokens (DOMINATING)"
                    )

        return warnings

    def log_stats(self, step: int):
        """Log expert usage summary."""
        log.info(f"Expert usage @ step {step}:")
        for layer_idx in range(self.num_moe_layers):
            fracs = self.get_fractions(layer_idx)
            if fracs.sum() == 0:
                continue
            entropy = self.get_entropy(layer_idx)
            frac_str = " ".join(f"{f:.1%}" for f in fracs.tolist())
            log.info(f"  Layer {layer_idx}: [{frac_str}] entropy={entropy:.3f}")

        warnings = self.check_health()
        for w in warnings:
            log.warning(f"  ⚠ {w}")

    def reset(self):
        """Reset all counters (call between evaluation windows)."""
        self.expert_counts = defaultdict(lambda: torch.zeros(self.num_routed_experts))
        self.total_tokens = defaultdict(int)


# ============================================================================
# MoE Components (imported from convert_to_moe_v2.py logic)
# ============================================================================

# We re-define the core MoE classes here so training scripts don't need
# convert_to_moe_v2.py at runtime. These must match the architecture exactly.

# Import from convert script if in same directory, otherwise use local definitions
_SCRIPT_DIR = Path(__file__).parent


def _import_moe_components():
    """Try to import MoE classes from convert_to_moe_v2.py, fall back to local."""
    try:
        sys.path.insert(0, str(_SCRIPT_DIR))
        from convert_to_moe_v2 import (
            MoELayer,
            QwenExpertMLP,
            TopKRouter,
            compute_auxiliary_losses,
            load_balancing_loss,
            router_z_loss,
        )
        return MoELayer, QwenExpertMLP, TopKRouter, compute_auxiliary_losses
    except ImportError:
        log.warning("Could not import from convert_to_moe_v2.py, using built-in definitions.")
        return None, None, None, None


# Try import; if fails, classes are defined inline below
_MoELayer, _QwenExpertMLP, _TopKRouter, _compute_aux = _import_moe_components()


# Fallback: define locally if import failed
if _TopKRouter is None:
    class _TopKRouter(nn.Module):
        def __init__(self, hidden_size: int, num_experts: int, top_k: int = 2):
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.gate = nn.Linear(hidden_size, num_experts, bias=False)

        def forward(self, hidden_states):
            router_logits = self.gate(hidden_states.to(self.gate.weight.dtype))
            router_logits = router_logits.float()
            router_probs = F.softmax(router_logits, dim=-1)
            top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
            top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-9)
            return top_k_probs, top_k_indices, router_logits


if _QwenExpertMLP is None:
    class _QwenExpertMLP(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int):
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


if _MoELayer is None:
    class _MoELayer(nn.Module):
        def __init__(self, hidden_size, intermediate_size, num_experts=8,
                     top_k=2, use_shared_expert=True):
            super().__init__()
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.num_experts = num_experts
            self.top_k = top_k
            self.use_shared_expert = use_shared_expert

            if use_shared_expert:
                self.shared_expert = _QwenExpertMLP(hidden_size, intermediate_size)
                self.num_routed_experts = num_experts - 1
            else:
                self.shared_expert = None
                self.num_routed_experts = num_experts

            self.experts = nn.ModuleList([
                _QwenExpertMLP(hidden_size, intermediate_size)
                for _ in range(self.num_routed_experts)
            ])
            self.router = _TopKRouter(hidden_size, self.num_routed_experts, top_k)
            self.capacity_factor = 1.5  # from README-practical.md

        def forward(self, hidden_states):
            original_shape = hidden_states.shape
            hidden_dim = hidden_states.shape[-1]

            if hidden_states.dim() == 3:
                hidden_flat = hidden_states.reshape(-1, hidden_dim)
            else:
                hidden_flat = hidden_states

            top_k_probs, top_k_indices, router_logits = self.router(hidden_flat)

            self._router_logits = router_logits
            self._top_k_indices = top_k_indices
            self._top_k_probs = top_k_probs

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

            if self.shared_expert is not None:
                output = output + self.shared_expert(hidden_flat)

            if len(original_shape) == 3:
                output = output.reshape(original_shape)

            return output


# Public names
TopKRouter = _TopKRouter
QwenExpertMLP = _QwenExpertMLP
MoELayer = _MoELayer


# ============================================================================
# Auxiliary Loss Functions
# ============================================================================


def load_balancing_loss(
    router_logits: torch.Tensor,
    top_k_indices: torch.Tensor,
    num_experts: int,
    alpha: float = 0.01,
) -> torch.Tensor:
    """
    Switch Transformer load balancing loss.

    L_balance = α · N · Σ_i (f_i · p_i)

    Prevents expert collapse / winner-take-all by penalizing
    the joint condition of being frequently selected AND having high probability.
    """
    num_tokens = router_logits.shape[0]
    probs = F.softmax(router_logits, dim=-1)

    expert_mask = torch.zeros(num_tokens, num_experts, device=router_logits.device)
    for k in range(top_k_indices.shape[1]):
        expert_mask.scatter_(1, top_k_indices[:, k:k + 1], 1.0)
    f = expert_mask.mean(dim=0)
    p = probs.mean(dim=0)

    return alpha * num_experts * (f * p).sum()


def router_z_loss(router_logits: torch.Tensor, beta: float = 0.001) -> torch.Tensor:
    """
    Router z-loss (ST-MoE). Prevents router logit explosion.

    L_z = β · mean(logsumexp(router_logits)²)
    """
    lse = torch.logsumexp(router_logits, dim=-1)
    return beta * (lse**2).mean()


def compute_total_auxiliary_loss(
    model: nn.Module,
    alpha: float = 0.01,
    beta: float = 0.001,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sum auxiliary losses across all MoE layers in the model.

    Call AFTER forward pass (MoE layers cache router state).

    Returns: (total_balance_loss, total_z_loss, combined)
    """
    total_balance = torch.tensor(0.0, device="cuda" if torch.cuda.is_available() else "cpu")
    total_z = torch.tensor(0.0, device="cuda" if torch.cuda.is_available() else "cpu")
    n_moe = 0

    for module in model.modules():
        if isinstance(module, MoELayer) and hasattr(module, "_router_logits"):
            bal = load_balancing_loss(
                module._router_logits,
                module._top_k_indices,
                module.num_routed_experts,
                alpha=alpha,
            )
            z = router_z_loss(module._router_logits, beta=beta)
            total_balance = total_balance + bal
            total_z = total_z + z
            n_moe += 1

    # Average across layers
    if n_moe > 0:
        total_balance = total_balance / n_moe
        total_z = total_z / n_moe

    return total_balance, total_z, total_balance + total_z


def update_expert_tracker(model: nn.Module, tracker: ExpertUsageTracker):
    """Update expert usage tracker from cached MoE layer state after forward pass."""
    moe_idx = 0
    for module in model.modules():
        if isinstance(module, MoELayer) and hasattr(module, "_top_k_indices"):
            tracker.update(moe_idx, module._top_k_indices)
            moe_idx += 1


# ============================================================================
# Model Loading
# ============================================================================


def load_moe_model(
    model_path: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, Any, Dict]:
    """
    Load a converted MoE model from convert_to_moe_v2.py output.

    Strategy:
    1. Load base Qwen2ForCausalLM architecture from transformers
    2. Replace MLP modules at MoE layer indices with MoELayer
    3. Load the converted weights (remap .moe. → .mlp. in state dict keys)

    Returns: (model, tokenizer, config_dict)
    """
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    model_dir = Path(model_path)
    config_path = model_dir / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"No config.json in {model_dir}")

    with open(config_path) as f:
        config = json.load(f)

    moe_config = config.get("moe", {})
    moe_layer_indices = moe_config.get("moe_layer_indices", [])
    num_experts = moe_config.get("num_experts", 8)
    top_k = moe_config.get("top_k", 2)
    use_shared = moe_config.get("use_shared_expert", True)

    log.info(f"Loading MoE model from {model_dir}")
    log.info(f"  MoE layers: {moe_layer_indices}")
    log.info(f"  Experts: {num_experts} (shared={use_shared}, top-{top_k})")

    # Step 1: Create base Qwen2 model (architecture only, random weights)
    # Filter config to only Qwen2Config-compatible keys
    qwen_config_keys = {
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "hidden_act",
        "max_position_embeddings", "initializer_range", "rms_norm_eps",
        "use_cache", "tie_word_embeddings", "rope_theta", "rope_scaling",
        "attention_dropout", "sliding_window",
    }
    qwen_kwargs = {k: v for k, v in config.items() if k in qwen_config_keys}
    qwen_cfg = Qwen2Config(**qwen_kwargs)

    log.info("  Creating base Qwen2 architecture...")
    model = Qwen2ForCausalLM(qwen_cfg)

    # Step 2: Replace MLP in MoE layers
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]

    for layer_idx in moe_layer_indices:
        moe_layer = MoELayer(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            use_shared_expert=use_shared,
        )
        model.model.layers[layer_idx].mlp = moe_layer
        log.info(f"  Layer {layer_idx}: replaced MLP → MoELayer")

    # Step 3: Load converted weights
    log.info("  Loading weights...")
    state_dict = _load_weights_from_dir(model_dir)

    # Remap keys: .moe. → .mlp. (convert script saves as .moe., model expects .mlp.)
    remapped_sd = {}
    for k, v in state_dict.items():
        new_k = k.replace(".moe.", ".mlp.")
        remapped_sd[new_k] = v

    # Load with strict=False to handle any minor mismatches, then check
    missing, unexpected = model.load_state_dict(remapped_sd, strict=False)

    if missing:
        # Filter out expected missing keys (e.g., lm_head when tied)
        real_missing = [k for k in missing if "lm_head" not in k or not config.get("tie_word_embeddings", True)]
        if real_missing:
            log.warning(f"  Missing keys ({len(real_missing)}): {real_missing[:5]}...")
    if unexpected:
        log.warning(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    # Cast to target dtype
    model = model.to(dtype)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  ✓ Model loaded: {total_params:,} params ({total_params/1e6:.1f}M)")
    log.info(f"  ✓ Trainable: {trainable_params:,} params")

    # Step 4: Load tokenizer
    log.info("  Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    except Exception:
        # Fallback: try loading from Qwen2.5-0.5B directly
        log.warning("  Tokenizer not found in model dir, trying Qwen/Qwen2.5-0.5B")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    log.info(f"  ✓ Tokenizer: vocab_size={tokenizer.vocab_size}")

    return model, tokenizer, config


def _load_weights_from_dir(model_dir: Path) -> Dict[str, torch.Tensor]:
    """Load weights from safetensors (preferred) or .bin files."""
    st_files = sorted(model_dir.glob("*.safetensors"))
    st_files = [f for f in st_files if "index" not in f.name]

    if st_files:
        from safetensors.torch import load_file
        state_dict = {}
        for sf in st_files:
            state_dict.update(load_file(str(sf)))
        return state_dict

    bin_files = sorted(model_dir.glob("*.bin"))
    if bin_files:
        state_dict = {}
        for bf in bin_files:
            state_dict.update(torch.load(str(bf), map_location="cpu", weights_only=True))
        return state_dict

    raise FileNotFoundError(f"No .safetensors or .bin files in {model_dir}")


def get_moe_layers(model: nn.Module) -> List[Tuple[int, MoELayer]]:
    """Find all MoELayer modules in the model with their layer indices."""
    moe_layers = []
    for name, module in model.named_modules():
        if isinstance(module, MoELayer):
            # Extract layer index from name like "model.layers.3.mlp"
            parts = name.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        moe_layers.append((layer_idx, module))
                    except ValueError:
                        pass
                    break
    return moe_layers


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


# ============================================================================
# Dataset Loading
# ============================================================================

# Alpaca prompt template
ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)

ALPACA_TEMPLATE_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


def format_alpaca(example: Dict[str, str]) -> str:
    """Format a single Alpaca-format example into a training string."""
    instruction = example.get("instruction", "")
    inp = example.get("input", "")
    output = example.get("output", "")

    if inp and inp.strip():
        return ALPACA_TEMPLATE_WITH_INPUT.format(
            instruction=instruction, input=inp, output=output
        )
    else:
        return ALPACA_TEMPLATE.format(instruction=instruction, output=output)


def _detect_format(data: List[Dict]) -> str:
    """Detect dataset format from first example."""
    if not data:
        return "unknown"
    first = data[0]
    if "instruction" in first:
        return "alpaca"
    elif "conversations" in first:
        return "sharegpt"
    elif "text" in first:
        return "text"
    elif "prompt" in first and "completion" in first:
        return "prompt_completion"
    else:
        return "unknown"


def _format_sharegpt(example: Dict) -> str:
    """Format ShareGPT conversation format."""
    parts = []
    for turn in example.get("conversations", []):
        role = turn.get("from", turn.get("role", ""))
        value = turn.get("value", turn.get("content", ""))
        if role in ("human", "user"):
            parts.append(f"### Instruction:\n{value}")
        elif role in ("gpt", "assistant"):
            parts.append(f"### Response:\n{value}")
    return "\n\n".join(parts)


def load_dataset(
    data_path: str,
    tokenizer: Any,
    max_length: int = 2048,
    val_split: float = 0.05,
    seed: int = 42,
) -> Tuple[Any, Any]:
    """
    Load training data from a directory or file.

    Supports:
    - Directory of .json/.jsonl files
    - Single .json file (list of examples)
    - Single .jsonl file (one example per line)

    Formats detected automatically:
    - Alpaca: {"instruction": ..., "input": ..., "output": ...}
    - ShareGPT: {"conversations": [{"from": "human", "value": ...}, ...]}
    - Text: {"text": ...}
    - Prompt/Completion: {"prompt": ..., "completion": ...}

    Returns: (train_dataset, val_dataset) as torch Datasets
    """
    data_path = Path(data_path)
    raw_data = []

    if data_path.is_dir():
        # Load all json/jsonl files from directory
        files = sorted(data_path.glob("*.json")) + sorted(data_path.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No .json/.jsonl files in {data_path}")

        for f in files:
            raw_data.extend(_load_json_file(f))
        log.info(f"Loaded {len(raw_data)} examples from {len(files)} files in {data_path}")
    elif data_path.is_file():
        raw_data = _load_json_file(data_path)
        log.info(f"Loaded {len(raw_data)} examples from {data_path}")
    else:
        raise FileNotFoundError(f"Data path not found: {data_path}")

    if not raw_data:
        raise ValueError(f"No examples loaded from {data_path}")

    # Detect format
    fmt = _detect_format(raw_data)
    log.info(f"  Detected format: {fmt}")

    # Format into training strings
    texts = []
    for example in raw_data:
        if fmt == "alpaca":
            texts.append(format_alpaca(example))
        elif fmt == "sharegpt":
            texts.append(_format_sharegpt(example))
        elif fmt == "text":
            texts.append(example["text"])
        elif fmt == "prompt_completion":
            texts.append(example["prompt"] + example["completion"])
        else:
            # Try to convert to string
            texts.append(json.dumps(example))

    # Tokenize
    log.info(f"  Tokenizing {len(texts)} examples (max_length={max_length})...")
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,  # We'll pad in the collator
        return_tensors=None,
    )

    # Filter out empty/too-short examples
    valid_indices = [i for i in range(len(texts)) if len(encodings["input_ids"][i]) > 10]
    log.info(f"  Valid examples: {len(valid_indices)}/{len(texts)}")

    # Split into train/val
    import random
    rng = random.Random(seed)
    rng.shuffle(valid_indices)

    val_size = max(1, int(len(valid_indices) * val_split))
    val_indices = valid_indices[:val_size]
    train_indices = valid_indices[val_size:]

    log.info(f"  Train: {len(train_indices)}, Val: {len(val_indices)}")

    train_dataset = TokenizedDataset(encodings, train_indices)
    val_dataset = TokenizedDataset(encodings, val_indices)

    return train_dataset, val_dataset


def _load_json_file(path: Path) -> List[Dict]:
    """Load examples from a .json or .jsonl file."""
    data = []
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    elif suffix == ".json":
        with open(path) as f:
            content = json.load(f)
        if isinstance(content, list):
            data = content
        elif isinstance(content, dict):
            # Single example or wrapped format
            if "data" in content:
                data = content["data"]
            elif "examples" in content:
                data = content["examples"]
            else:
                data = [content]
    return data


class TokenizedDataset(torch.utils.data.Dataset):
    """Simple dataset wrapping pre-tokenized examples."""

    def __init__(self, encodings: Dict, indices: List[int]):
        self.input_ids = [encodings["input_ids"][i] for i in indices]
        self.attention_mask = [encodings["attention_mask"][i] for i in indices]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }


class DataCollatorWithPadding:
    """
    Collate tokenized examples into padded batches for causal LM training.

    - Pads input_ids and attention_mask to max length in batch
    - Sets labels = input_ids (shifted internally by the model)
    - Pads labels with -100 (ignored in cross-entropy loss)
    """

    def __init__(self, tokenizer, max_length: int = 2048):
        self.pad_token_id = tokenizer.pad_token_id
        self.max_length = max_length

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = min(
            max(len(item["input_ids"]) for item in batch),
            self.max_length,
        )

        input_ids = []
        attention_mask = []
        labels = []

        for item in batch:
            ids = item["input_ids"][:max_len]
            mask = item["attention_mask"][:max_len]

            # Pad to max_len
            pad_len = max_len - len(ids)
            ids_padded = torch.cat([ids, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
            mask_padded = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])

            # Labels: same as input_ids but -100 for padding
            lab = ids_padded.clone()
            lab[mask_padded == 0] = -100

            input_ids.append(ids_padded)
            attention_mask.append(mask_padded)
            labels.append(lab)

        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }


# ============================================================================
# Checkpoint Management
# ============================================================================


def save_checkpoint(
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    step: int,
    epoch: int,
    loss: float,
    output_dir: str,
    is_best: bool = False,
    extra: Optional[Dict] = None,
):
    """
    Save a training checkpoint.

    Saves:
    - model weights (safetensors if available, else .bin)
    - optimizer state
    - scheduler state
    - training metadata (step, epoch, loss)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save model weights
    state_dict = model.state_dict()
    # Break shared memory references (e.g., tied embeddings/lm_head)
    state_dict = {k: v.clone().contiguous() if v.is_shared() else v for k, v in state_dict.items()}
    try:
        from safetensors.torch import save_file
        save_file(state_dict, str(out_path / "model.safetensors"))
    except ImportError:
        torch.save(state_dict, str(out_path / "model.bin"))

    # Save optimizer + scheduler
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "step": step,
            "epoch": epoch,
            "loss": loss,
            **(extra or {}),
        },
        str(out_path / "training_state.pt"),
    )

    # Save metadata
    meta = {
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "is_best": is_best,
        "params": sum(p.numel() for p in model.parameters()),
    }
    if extra:
        meta.update({k: v for k, v in extra.items() if isinstance(v, (int, float, str, bool))})

    with open(out_path / "checkpoint_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"  ✓ Checkpoint saved to {out_path}/ (step={step}, loss={loss:.4f})")


def load_checkpoint(
    model: nn.Module,
    optimizer: Any = None,
    scheduler: Any = None,
    checkpoint_dir: str = None,
) -> Dict[str, Any]:
    """
    Load a training checkpoint.

    Returns metadata dict with step, epoch, loss.
    """
    ckpt_path = Path(checkpoint_dir)

    # Load model weights
    try:
        from safetensors.torch import load_file
        state_dict = load_file(str(ckpt_path / "model.safetensors"))
    except (ImportError, FileNotFoundError):
        state_dict = torch.load(str(ckpt_path / "model.bin"), map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=False)

    # Load optimizer + scheduler
    meta = {}
    state_path = ckpt_path / "training_state.pt"
    if state_path.exists():
        state = torch.load(str(state_path), map_location="cpu", weights_only=False)
        if optimizer and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        meta = {
            "step": state.get("step", 0),
            "epoch": state.get("epoch", 0),
            "loss": state.get("loss", float("inf")),
        }

    log.info(f"  ✓ Checkpoint loaded from {ckpt_path}")
    return meta


def save_model_final(
    model: nn.Module,
    tokenizer: Any,
    config: Dict,
    output_dir: str,
):
    """
    Save the final model with config and tokenizer for inference.

    This saves everything needed to reload the model later.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save weights
    # Remap keys back: .mlp. → .moe. for MoE layers (match convert_to_moe_v2 format)
    state_dict = model.state_dict()
    moe_indices = set(config.get("moe", {}).get("moe_layer_indices", []))

    remapped_sd = {}
    for k, v in state_dict.items():
        # Check if this key belongs to a MoE layer
        is_moe = False
        for idx in moe_indices:
            if f"model.layers.{idx}.mlp." in k:
                # Check it's actually a MoE key (has experts/router/shared_expert)
                after_mlp = k.split(f"model.layers.{idx}.mlp.")[-1]
                if any(after_mlp.startswith(p) for p in ("experts.", "router.", "shared_expert.")):
                    is_moe = True
                    break

        if is_moe:
            new_k = k.replace(".mlp.", ".moe.")
        else:
            new_k = k
        # Break shared memory references
        remapped_sd[new_k] = v.clone().contiguous() if v.is_shared() else v

    try:
        from safetensors.torch import save_file
        save_file(remapped_sd, str(out_path / "model.safetensors"))
    except ImportError:
        torch.save(remapped_sd, str(out_path / "model.bin"))

    # Save config
    with open(out_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Save tokenizer
    tokenizer.save_pretrained(str(out_path))

    total_params = sum(v.numel() for v in remapped_sd.values())
    log.info(f"✓ Final model saved to {out_path}/ ({total_params/1e6:.1f}M params)")


# ============================================================================
# Optimizer Setup Helpers
# ============================================================================


def create_optimizer_8bit(model: nn.Module, lr: float, weight_decay: float = 0.01,
                          betas: Tuple[float, float] = (0.9, 0.95),
                          eps: float = 1e-8) -> Any:
    """
    Create 8-bit AdamW optimizer (bitsandbytes).

    Falls back to Adafactor or standard AdamW with clear warnings if
    bitsandbytes is not available (common on ROCm).

    Memory trade-off:
    - fp32 AdamW: 8 bytes/param for optimizer states (~9.84 GB for 1.23B params)
    - 8-bit AdamW: ~2 bytes/param (~2.46 GB) — biggest single memory win
    - Adafactor: ~0 extra memory, but less stable for fine-tuning
    """
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        log.info(f"✓ Using 8-bit AdamW (bitsandbytes) — saves ~7 GB VRAM")
        return optimizer
    except ImportError:
        log.warning("=" * 60)
        log.warning("  bitsandbytes not available!")
        log.warning("  This is common on ROCm. Options:")
        log.warning("    pip install bitsandbytes-rocm  (if available)")
        log.warning("    pip install bitsandbytes       (may need build from source)")
        log.warning("  Falling back to Adafactor (near-zero optimizer memory)")
        log.warning("=" * 60)
    except Exception as e:
        log.warning(f"bitsandbytes error: {e}")
        log.warning("Falling back to Adafactor")

    # Fallback: try Adafactor
    try:
        from transformers import Adafactor
        optimizer = Adafactor(
            model.parameters(),
            lr=lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=weight_decay,
        )
        log.info("✓ Using Adafactor (near-zero optimizer memory, but less stable)")
        return optimizer
    except ImportError:
        pass

    # Last resort: standard AdamW
    log.warning("Using standard AdamW — this will use ~9.84 GB for optimizer states!")
    log.warning("You may run out of VRAM. Consider installing bitsandbytes.")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    return optimizer


# ============================================================================
# Misc Utilities
# ============================================================================


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def estimate_training_time(
    total_steps: int,
    step_time_seconds: float = 5.0,
) -> str:
    """Estimate total training time as a human-readable string."""
    total_seconds = total_steps * step_time_seconds
    hours = total_seconds / 3600
    if hours < 1:
        return f"~{total_seconds/60:.0f} minutes"
    return f"~{hours:.1f} hours"


def format_num(n: int) -> str:
    """Format a large number with commas: 1234567 → '1,234,567'."""
    return f"{n:,}"
