#!/usr/bin/env python3
"""
train_stage2.py — LoRA fine-tuning of Stage 1 model on Dataset B

Stage 2 of the two-stage training plan from README-practical.md:
  - Base model frozen (Stage 1 checkpoint)
  - LoRA adapters on: q_proj, v_proj, gate (router) — key attention + routing modules
  - rank=64, alpha=128 (scaling factor = alpha/rank = 2)
  - Learning rate: 5e-6 (10× lower than Stage 1) — gentle adaptation
  - Standard AdamW (only ~10M params need optimizer states, fits easily)
  - Optional: merge LoRA weights back into base model

Why LoRA instead of full fine-tuning?
  - Prevents catastrophic forgetting of Dataset A knowledge
  - Only ~10M trainable params vs 1.23B — 100× less
  - VRAM usage: ~3.8 GB total (plenty of headroom for larger batches)
  - Router behavior preserved since expert weights are frozen
  - LoRA on gate modules lets routing adapt to Dataset B patterns

Hardware target: Single AMD RX 7600 XT, 16GB VRAM, ROCm 6.x
Expected: ~1,450-2,175 steps, ~1.5-2.5 hours

VRAM Budget:
  Model weights (bf16, frozen):  ~2.46 GB
  LoRA adapters (bf16):          ~0.02 GB
  Gradients (LoRA only):         ~0.02 GB
  Optimizer states (fp32):       ~0.08 GB
  Activations:                   ~0.7 GB
  Framework overhead:            ~0.5 GB
  Total:                         ~3.8 GB  (12.2 GB headroom!)

Usage:
    python train_stage2.py \\
        --model-path ./checkpoints/stage1/final \\
        --data-path training-data/final-training-data-v4.5-B/ \\
        --output-dir ./checkpoints/stage2

    # Merge LoRA into base model after training
    python train_stage2.py --merge-only \\
        --model-path ./checkpoints/stage1/final \\
        --lora-path ./checkpoints/stage2/final \\
        --merge-output-dir ./models/qwen-moe-final

Oracle 🔮 — March 2026
"Depth before speed, truth before comfort."
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader

from utils import (
    DataCollatorWithPadding,
    ExpertUsageTracker,
    MoELayer,
    check_rocm,
    compute_total_auxiliary_loss,
    count_parameters,
    estimate_training_time,
    format_num,
    get_moe_layers,
    get_vram_usage,
    load_dataset,
    load_moe_model,
    log_vram,
    peak_vram_gb,
    print_gpu_info,
    reset_peak_vram,
    save_checkpoint,
    save_model_final,
    set_seed,
    setup_logging,
    update_expert_tracker,
)

log = setup_logging("stage2")


# ============================================================================
# LoRA Implementation
# ============================================================================

# We implement LoRA directly rather than depending on peft, to keep the
# pipeline self-contained and avoid potential ROCm compatibility issues.
# If peft is available, we provide a merge_and_save() that uses it.


class LoRALinear(nn.Module):
    """
    LoRA adapter wrapping an existing nn.Linear layer.

    Computes: y = frozen_linear(x) + (alpha/rank) * B @ A @ x

    Where:
      - A: (rank, in_features) initialized with Kaiming uniform
      - B: (out_features, rank) initialized to zero
      - At init, the adapter output is zero → model starts exactly at Stage 1

    Memory: only A and B are trainable. For rank=64 on a 896-dim layer:
      A: 64 × 896 = 57,344 params
      B: 896 × 64 = 57,344 params
      Total: ~115K params per adapted layer (vs 802K for the full weight)
    """

    def __init__(
        self,
        original: nn.Linear,
        rank: int = 64,
        alpha: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # 128/64 = 2.0

        in_features = original.in_features
        out_features = original.out_features

        # LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize: A with Kaiming, B with zeros → adapter starts as identity
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # Freeze the original weight
        self.original.weight.requires_grad_(False)
        if self.original.bias is not None:
            self.original.bias.requires_grad_(False)

    @property
    def weight(self):
        """Expose original weight for compatibility (e.g., router dtype access)."""
        return self.original.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original output (frozen)
        original_out = self.original(x)
        # LoRA delta (trainable)
        lora_out = self.lora_B(self.lora_A(self.dropout(x)))
        return original_out + self.scaling * lora_out

    def merge_weights(self) -> nn.Linear:
        """Merge LoRA weights into the original linear layer (irreversible)."""
        with torch.no_grad():
            # W_merged = W_original + scaling * B @ A
            merged_weight = (
                self.original.weight.data
                + self.scaling * self.lora_B.weight.data @ self.lora_A.weight.data
            )
            merged = nn.Linear(
                self.original.in_features,
                self.original.out_features,
                bias=self.original.bias is not None,
            )
            merged.weight.data.copy_(merged_weight)
            if self.original.bias is not None:
                merged.bias.data.copy_(self.original.bias.data)
        return merged


def apply_lora(
    model: nn.Module,
    target_modules: list,
    rank: int = 64,
    alpha: int = 128,
    dropout: float = 0.05,
) -> int:
    """
    Apply LoRA adapters to target modules in the model.

    target_modules: list of module name suffixes to match (e.g., ["q_proj", "v_proj", "gate"])

    The "gate" target matches router gate projections in MoE layers,
    allowing the routing to adapt to Dataset B without changing expert weights.

    Returns: number of adapted modules
    """
    adapted = 0

    # We need to replace modules in-place, so collect them first
    replacements = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if this module matches any target
            should_adapt = any(name.endswith(t) or f".{t}" in name for t in target_modules)
            if should_adapt:
                replacements.append((name, module))

    for name, module in replacements:
        # Navigate to parent and replace
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        lora_module = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, parts[-1], lora_module)
        adapted += 1
        log.info(f"  LoRA → {name} (rank={rank}, {module.in_features}×{module.out_features})")

    return adapted


def freeze_base_model(model: nn.Module):
    """Freeze all parameters except LoRA adapters."""
    # First freeze everything
    for param in model.parameters():
        param.requires_grad_(False)

    # Then unfreeze LoRA parameters
    lora_params = 0
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)
            lora_params += param.numel()

    return lora_params


def get_lora_state_dict(model: nn.Module) -> dict:
    """Extract only LoRA adapter weights from the model."""
    lora_sd = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_sd[name] = param.data.clone()
    return lora_sd


def load_lora_state_dict(model: nn.Module, lora_sd: dict):
    """Load LoRA adapter weights into the model."""
    model_sd = model.state_dict()
    for name, param in lora_sd.items():
        if name in model_sd:
            model_sd[name].copy_(param)
        else:
            log.warning(f"LoRA key not found in model: {name}")


def merge_and_save(
    model_path: str,
    lora_path: str,
    output_dir: str,
):
    """
    Merge LoRA adapters into the base model and save.

    This creates a standalone model with no adapter dependency.
    CAUTION: merging is irreversible — keep the original checkpoint + adapter as backup.
    """
    log.info("=" * 64)
    log.info("  Merging LoRA adapters into base model")
    log.info("=" * 64)

    # Load base model
    log.info(f"Loading base model from {model_path}")
    model, tokenizer, config = load_moe_model(model_path, device="cpu", dtype=torch.bfloat16)

    # Load LoRA config
    lora_config_path = Path(lora_path) / "lora_config.json"
    if lora_config_path.exists():
        with open(lora_config_path) as f:
            lora_config = json.load(f)
    else:
        log.warning("No lora_config.json found, using defaults")
        lora_config = {"rank": 64, "alpha": 128, "dropout": 0.05,
                       "target_modules": ["q_proj", "v_proj", "gate"]}

    # Apply LoRA structure
    apply_lora(
        model,
        target_modules=lora_config["target_modules"],
        rank=lora_config["rank"],
        alpha=lora_config["alpha"],
        dropout=lora_config.get("dropout", 0.05),
    )

    # Load LoRA weights
    lora_weights_path = Path(lora_path) / "lora_weights.pt"
    if lora_weights_path.exists():
        lora_sd = torch.load(str(lora_weights_path), map_location="cpu", weights_only=True)
        load_lora_state_dict(model, lora_sd)
        log.info(f"  Loaded LoRA weights ({len(lora_sd)} tensors)")
    else:
        log.error(f"No lora_weights.pt found in {lora_path}")
        sys.exit(1)

    # Merge each LoRA module back into original
    merged_count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)

            merged_linear = module.merge_weights()
            setattr(parent, parts[-1], merged_linear)
            merged_count += 1

    log.info(f"  Merged {merged_count} LoRA modules")

    # Save merged model
    out_path = Path(output_dir)
    save_model_final(model, tokenizer, config, str(out_path))

    log.info(f"\n  ✓ Merged model saved to {out_path}/")
    log.info(f"  ⚠ Keep the original checkpoint + adapter as backup (merging is irreversible)")


# ============================================================================
# Training Loop
# ============================================================================


def train(args):
    """Main training function for Stage 2: LoRA fine-tuning."""

    log.info("=" * 64)
    log.info("  STAGE 2: LoRA Fine-Tuning on Dataset B")
    log.info("=" * 64)

    # ----------------------------------------------------------------
    # 1. Environment checks
    # ----------------------------------------------------------------
    set_seed(args.seed)
    gpu_info = print_gpu_info()

    if not gpu_info["available"]:
        log.error("No GPU available. Cannot train. Exiting.")
        sys.exit(1)

    device = torch.device("cuda:0")
    use_bf16 = gpu_info["bf16_supported"] and args.bf16
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if use_bf16:
        log.info("✓ Using bf16 mixed precision")

    # ----------------------------------------------------------------
    # 2. Load Stage 1 model
    # ----------------------------------------------------------------
    log.info(f"\nLoading Stage 1 model from {args.model_path}")
    model, tokenizer, config = load_moe_model(
        args.model_path, device="cpu", dtype=compute_dtype
    )

    # ----------------------------------------------------------------
    # 3. Apply LoRA adapters
    # ----------------------------------------------------------------
    log.info(f"\nApplying LoRA adapters (rank={args.lora_rank}, alpha={args.lora_alpha})")
    num_adapted = apply_lora(
        model,
        target_modules=args.lora_target_modules,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    log.info(f"  ✓ Adapted {num_adapted} modules")

    if num_adapted == 0:
        log.error("No modules matched target_modules. Check --lora-target-modules.")
        log.error(f"  Targets: {args.lora_target_modules}")
        log.error("  Available modules:")
        for name, _ in model.named_modules():
            if isinstance(_, nn.Linear):
                log.error(f"    {name}")
        sys.exit(1)

    # Freeze base, unfreeze LoRA
    lora_param_count = freeze_base_model(model)
    params = count_parameters(model)

    log.info(f"  Total params:     {format_num(params['total'])} ({params['total']/1e6:.1f}M)")
    log.info(f"  Trainable (LoRA): {format_num(params['trainable'])} ({params['trainable']/1e6:.1f}M)")
    log.info(f"  Frozen:           {format_num(params['frozen'])} ({params['frozen']/1e6:.1f}M)")
    log.info(f"  Trainable ratio:  {params['trainable']/params['total']*100:.2f}%")

    # Enable gradient checkpointing if requested
    # With LoRA this is less critical (activations are smaller), but still helps
    if args.gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            log.info("✓ Gradient checkpointing enabled")

    model.to(device)
    log_vram("model + LoRA loaded")

    # Identify MoE layers for expert tracking
    moe_layers = get_moe_layers(model)
    log.info(f"  MoE layers: {len(moe_layers)} at indices {[idx for idx, _ in moe_layers]}")

    # ----------------------------------------------------------------
    # 4. Load data
    # ----------------------------------------------------------------
    log.info(f"\nLoading dataset from {args.data_path}")
    train_dataset, val_dataset = load_dataset(
        args.data_path,
        tokenizer,
        max_length=args.max_seq_length,
        val_split=args.val_split,
        seed=args.seed,
    )
    log.info(f"  Train: {len(train_dataset)} examples")
    log.info(f"  Val:   {len(val_dataset)} examples")

    collator = DataCollatorWithPadding(tokenizer, max_length=args.max_seq_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

    # ----------------------------------------------------------------
    # 5. Calculate training schedule
    # ----------------------------------------------------------------
    steps_per_epoch = len(train_loader) // args.gradient_accumulation_steps
    total_steps = steps_per_epoch * args.num_epochs
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps

    log.info(f"\n{'─' * 40}")
    log.info(f"  Training Configuration")
    log.info(f"{'─' * 40}")
    log.info(f"  Micro batch size:    {args.batch_size}")
    log.info(f"  Gradient accum:      {args.gradient_accumulation_steps}")
    log.info(f"  Effective batch:     {effective_batch_size}")
    log.info(f"  Epochs:              {args.num_epochs}")
    log.info(f"  Steps per epoch:     {steps_per_epoch}")
    log.info(f"  Total steps:         {total_steps}")
    log.info(f"  Warmup steps:        {args.warmup_steps}")
    log.info(f"  Learning rate:       {args.learning_rate}")
    log.info(f"  LoRA rank:           {args.lora_rank}")
    log.info(f"  LoRA alpha:          {args.lora_alpha}")
    log.info(f"  LoRA dropout:        {args.lora_dropout}")
    log.info(f"  LoRA targets:        {args.lora_target_modules}")
    log.info(f"  Estimated time:      {estimate_training_time(total_steps, 4.0)}")
    log.info(f"{'─' * 40}")

    # ----------------------------------------------------------------
    # 6. Create optimizer
    # ----------------------------------------------------------------
    # LoRA has very few params (~10M), so full fp32 AdamW fits easily
    # No need for 8-bit optimizer here — optimizer states are only ~80 MB
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.epsilon,
        weight_decay=args.weight_decay,
    )
    log.info(f"✓ Using full fp32 AdamW (LoRA params small enough: ~{params['trainable']/1e6:.1f}M)")
    log_vram("optimizer created")

    # ----------------------------------------------------------------
    # 7. LR scheduler (cosine with warmup)
    # ----------------------------------------------------------------
    def lr_lambda(current_step: int) -> float:
        if current_step < args.warmup_steps:
            return current_step / max(1, args.warmup_steps)
        progress = (current_step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----------------------------------------------------------------
    # 8. Training loop
    # ----------------------------------------------------------------
    model.train()
    reset_peak_vram()

    num_routed = moe_layers[0][1].num_routed_experts if moe_layers else 7
    tracker = ExpertUsageTracker(len(moe_layers), num_routed)

    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    running_loss = 0.0
    running_ce_loss = 0.0
    running_bal_loss = 0.0
    running_z_loss = 0.0
    log_interval_losses = []
    train_start_time = time.time()

    log.info(f"\n{'=' * 64}")
    log.info(f"  Training started!")
    log.info(f"{'=' * 64}\n")

    try:
        for epoch in range(args.num_epochs):
            micro_step = 0

            for batch_idx, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}

                with autocast("cuda", dtype=compute_dtype, enabled=use_bf16):
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    ce_loss = outputs.loss

                    # Auxiliary losses — still important to monitor even in LoRA
                    # The router gate is being adapted, so routing behavior may shift
                    balance_loss, z_loss, aux_loss = compute_total_auxiliary_loss(
                        model,
                        alpha=args.balance_loss_weight,
                        beta=args.z_loss_weight,
                    )
                    loss = ce_loss + aux_loss
                    loss = loss / args.gradient_accumulation_steps

                loss.backward()

                running_loss += loss.item() * args.gradient_accumulation_steps
                running_ce_loss += ce_loss.item()
                running_bal_loss += balance_loss.item()
                running_z_loss += z_loss.item()

                update_expert_tracker(model, tracker)

                micro_step += 1

                if micro_step % args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    global_step += 1
                    avg_factor = args.logging_steps * args.gradient_accumulation_steps

                    # Logging
                    if global_step % args.logging_steps == 0:
                        avg_loss = running_loss / avg_factor
                        avg_ce = running_ce_loss / avg_factor
                        avg_bal = running_bal_loss / avg_factor
                        avg_z = running_z_loss / avg_factor
                        current_lr = scheduler.get_last_lr()[0]
                        vram = get_vram_usage()

                        elapsed = time.time() - train_start_time
                        steps_per_sec = global_step / elapsed if elapsed > 0 else 0
                        eta_seconds = (total_steps - global_step) / steps_per_sec if steps_per_sec > 0 else 0
                        eta_str = f"{eta_seconds/3600:.1f}h" if eta_seconds > 3600 else f"{eta_seconds/60:.0f}m"

                        log.info(
                            f"Step {global_step}/{total_steps} | "
                            f"loss={avg_loss:.4f} (ce={avg_ce:.4f} bal={avg_bal:.5f} z={avg_z:.6f}) | "
                            f"lr={current_lr:.2e} | "
                            f"VRAM={vram['allocated']:.1f}/{vram['total']:.1f}GB | "
                            f"ETA={eta_str}"
                        )

                        log_interval_losses.append({
                            "step": global_step,
                            "loss": avg_loss,
                            "ce_loss": avg_ce,
                            "balance_loss": avg_bal,
                            "z_loss": avg_z,
                            "lr": current_lr,
                            "vram_gb": vram["allocated"],
                        })

                        running_loss = 0.0
                        running_ce_loss = 0.0
                        running_bal_loss = 0.0
                        running_z_loss = 0.0

                    # Expert usage
                    if global_step % args.expert_log_steps == 0:
                        tracker.log_stats(global_step)
                        # Check if routing distribution shifted dramatically from Stage 1
                        warnings = tracker.check_health()
                        if warnings:
                            log.warning("  Expert routing has shifted — monitor for catastrophic forgetting")
                        tracker.reset()

                    # Validation
                    if global_step % args.eval_steps == 0:
                        val_loss = evaluate(model, val_loader, device, compute_dtype, use_bf16, args)
                        log.info(f"  ✦ Validation loss: {val_loss:.4f} (best: {best_val_loss:.4f})")

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                            # Save best LoRA adapter
                            _save_lora_checkpoint(
                                model, args, global_step, epoch, val_loss,
                                os.path.join(args.output_dir, "best"),
                                is_best=True,
                            )
                        else:
                            patience_counter += 1
                            log.warning(
                                f"  Validation loss did not improve. "
                                f"Patience: {patience_counter}/{args.patience}"
                            )

                        if patience_counter >= args.patience:
                            log.warning(f"  Early stopping at step {global_step}")
                            break

                        model.train()

                    # Checkpoint
                    if global_step % args.save_steps == 0:
                        _save_lora_checkpoint(
                            model, args, global_step, epoch, running_loss,
                            os.path.join(args.output_dir, f"checkpoint-{global_step}"),
                        )

                    if global_step >= total_steps:
                        break

            if patience_counter >= args.patience or global_step >= total_steps:
                break

            log.info(f"\n  ═══ Epoch {epoch + 1}/{args.num_epochs} complete ═══\n")

    except KeyboardInterrupt:
        log.warning("\nTraining interrupted!")
        _save_lora_checkpoint(
            model, args, global_step, 0, running_loss,
            os.path.join(args.output_dir, "interrupted"),
        )

    # ----------------------------------------------------------------
    # 9. Save final adapter
    # ----------------------------------------------------------------
    total_time = time.time() - train_start_time
    hours = total_time / 3600

    log.info(f"\n{'=' * 64}")
    log.info(f"  Training Complete!")
    log.info(f"{'=' * 64}")
    log.info(f"  Total steps:      {global_step}")
    log.info(f"  Total time:       {hours:.1f} hours")
    log.info(f"  Best val loss:    {best_val_loss:.4f}")
    log.info(f"  Peak VRAM:        {peak_vram_gb():.2f} GB")

    final_dir = os.path.join(args.output_dir, "final")
    _save_lora_checkpoint(model, args, global_step, args.num_epochs, best_val_loss, final_dir)

    # Save training log
    log_path = os.path.join(args.output_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump({
            "config": vars(args),
            "total_steps": global_step,
            "total_time_hours": hours,
            "best_val_loss": best_val_loss,
            "peak_vram_gb": peak_vram_gb(),
            "loss_history": log_interval_losses,
        }, f, indent=2, default=str)

    log.info(f"  ✓ Training log: {log_path}")
    log.info(f"  ✓ Final adapter: {final_dir}/")
    log.info(f"  ✓ Best adapter:  {os.path.join(args.output_dir, 'best')}/")

    # Optional auto-merge
    if args.auto_merge:
        merge_dir = os.path.join(args.output_dir, "merged")
        log.info(f"\nAuto-merging LoRA into base model → {merge_dir}/")
        merge_and_save(args.model_path, final_dir, merge_dir)


# ============================================================================
# Helpers
# ============================================================================


def _save_lora_checkpoint(
    model: nn.Module,
    args,
    step: int,
    epoch: int,
    loss: float,
    output_dir: str,
    is_best: bool = False,
):
    """Save LoRA adapter weights + config."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save LoRA weights only (not the full model)
    lora_sd = get_lora_state_dict(model)
    torch.save(lora_sd, str(out_path / "lora_weights.pt"))

    # Save LoRA config for reproducibility
    lora_config = {
        "rank": args.lora_rank,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target_modules": args.lora_target_modules,
        "base_model_path": args.model_path,
    }
    with open(out_path / "lora_config.json", "w") as f:
        json.dump(lora_config, f, indent=2)

    # Save metadata
    meta = {
        "step": step,
        "epoch": epoch,
        "loss": float(loss) if isinstance(loss, (int, float)) else 0.0,
        "is_best": is_best,
        "lora_params": sum(v.numel() for v in lora_sd.values()),
    }
    with open(out_path / "checkpoint_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"  ✓ LoRA checkpoint saved to {out_path}/ (step={step})")


def evaluate(model, val_loader, device, compute_dtype, use_bf16, args):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast("cuda", dtype=compute_dtype, enabled=use_bf16):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                ce_loss = outputs.loss
                balance_loss, z_loss, aux_loss = compute_total_auxiliary_loss(
                    model, alpha=args.balance_loss_weight, beta=args.z_loss_weight,
                )
                loss = ce_loss + aux_loss
            total_loss += loss.item()
            total_steps += 1

    return total_loss / max(total_steps, 1)


# ============================================================================
# CLI
# ============================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 2: LoRA fine-tuning on Dataset B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train LoRA on Dataset B
  python train_stage2.py \\
      --model-path ./checkpoints/stage1/final \\
      --data-path training-data/final-training-data-v4.5-B/

  # Train with auto-merge at the end
  python train_stage2.py \\
      --model-path ./checkpoints/stage1/final \\
      --data-path training-data/final-training-data-v4.5-B/ \\
      --auto-merge

  # Merge-only (no training)
  python train_stage2.py --merge-only \\
      --model-path ./checkpoints/stage1/final \\
      --lora-path ./checkpoints/stage2/final \\
      --merge-output-dir ./models/qwen-moe-final
""",
    )

    # Merge-only mode
    p.add_argument("--merge-only", action="store_true",
                    help="Skip training, just merge LoRA adapter into base model")
    p.add_argument("--lora-path", type=str, default=None,
                    help="Path to LoRA adapter (for --merge-only)")
    p.add_argument("--merge-output-dir", type=str, default=None,
                    help="Output dir for merged model (for --merge-only)")

    # Model & data
    p.add_argument("--model-path", type=str, required=True,
                    help="Path to Stage 1 checkpoint (final model)")
    p.add_argument("--data-path", type=str, default=None,
                    help="Path to Dataset B training data")
    p.add_argument("--output-dir", type=str, default="./checkpoints/stage2",
                    help="Output directory for LoRA checkpoints")

    # LoRA hyperparameters (from README-practical.md §4)
    p.add_argument("--lora-rank", type=int, default=64,
                    help="LoRA rank (default: 64)")
    p.add_argument("--lora-alpha", type=int, default=128,
                    help="LoRA alpha for scaling (default: 128, scaling=alpha/rank=2)")
    p.add_argument("--lora-dropout", type=float, default=0.05,
                    help="LoRA dropout (default: 0.05)")
    p.add_argument("--lora-target-modules", nargs="+",
                    default=["q_proj", "v_proj", "gate"],
                    help="Module name suffixes to adapt (default: q_proj v_proj gate)")

    # Training hyperparameters
    # Note: README-practical.md §4 specifies lr=1e-4 for LoRA, but the task
    # says 5e-6 (10× lower than Stage 1's 2e-5). Using 5e-6 per task spec.
    p.add_argument("--batch-size", type=int, default=4,
                    help="Micro batch size (default: 4 — LoRA uses much less VRAM)")
    p.add_argument("--gradient-accumulation-steps", type=int, default=4,
                    help="Gradient accumulation (default: 4, effective batch=16)")
    p.add_argument("--num-epochs", type=int, default=3,
                    help="Number of epochs (default: 3)")
    p.add_argument("--learning-rate", type=float, default=5e-6,
                    help="Peak learning rate (default: 5e-6, 10× lower than Stage 1)")
    p.add_argument("--warmup-steps", type=int, default=50,
                    help="Warmup steps (default: 50)")
    p.add_argument("--weight-decay", type=float, default=0.01,
                    help="Weight decay (default: 0.01)")
    p.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="Gradient clipping (default: 1.0)")
    p.add_argument("--max-seq-length", type=int, default=2048,
                    help="Max sequence length (default: 2048)")

    # Optimizer
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--epsilon", type=float, default=1e-8)

    # MoE auxiliary losses
    p.add_argument("--balance-loss-weight", type=float, default=0.01)
    p.add_argument("--z-loss-weight", type=float, default=0.001)

    # Memory
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")

    # Logging & saving
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--expert-log-steps", type=int, default=200)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--auto-merge", action="store_true",
                    help="Automatically merge LoRA into base model after training")

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)

    args = p.parse_args()

    # Validate
    if args.merge_only:
        if not args.lora_path:
            p.error("--merge-only requires --lora-path")
        if not args.merge_output_dir:
            args.merge_output_dir = str(Path(args.lora_path).parent / "merged")
    elif not args.data_path:
        p.error("--data-path is required for training (use --merge-only to skip)")

    return args


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    args = parse_args()

    if args.merge_only:
        merge_and_save(args.model_path, args.lora_path, args.merge_output_dir)
    else:
        train(args)
