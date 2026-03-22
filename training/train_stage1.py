#!/usr/bin/env python3
"""
train_stage1.py — Full fine-tuning of MoE model on Dataset A

Stage 1 of the two-stage training plan from README-practical.md:
  - All parameters trainable (experts, router, attention, embeddings)
  - 8-bit AdamW (bitsandbytes) to fit in 16GB VRAM
  - bf16 mixed precision with fp32 router logits
  - Gradient checkpointing for activation memory
  - Cosine LR schedule with warmup
  - Auxiliary losses: load balancing + router z-loss
  - Early stopping on validation loss (patience=3)

Hardware target: Single AMD RX 7600 XT, 16GB VRAM, ROCm 6.x
Expected: ~2,175 steps, ~2.5-3.5 hours

VRAM Budget (with 8-bit AdamW):
  Model weights (bf16):     ~2.46 GB
  Gradients (bf16):         ~2.46 GB
  8-bit optimizer states:   ~2.46 GB
  Activations (grad ckpt):  ~0.7 GB
  Framework overhead:       ~0.5 GB
  Total:                    ~8.6 GB (plenty of headroom for bs=2)

Usage:
    python train_stage1.py \\
        --model-path ./models/qwen-moe-0.5b \\
        --data-path training-data/final-training-data-v4.5-A/ \\
        --output-dir ./checkpoints/stage1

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
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader

# Local utilities
from utils import (
    DataCollatorWithPadding,
    ExpertUsageTracker,
    MoELayer,
    check_rocm,
    compute_total_auxiliary_loss,
    count_parameters,
    create_optimizer_8bit,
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

log = setup_logging("stage1")


# ============================================================================
# Training Loop
# ============================================================================


def train(args):
    """Main training function for Stage 1: full fine-tuning."""

    log.info("=" * 64)
    log.info("  STAGE 1: Full Fine-Tuning on Dataset A")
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

    if use_bf16:
        log.info("✓ Using bf16 mixed precision (native RDNA 3 support)")
        compute_dtype = torch.bfloat16
    else:
        log.warning("bf16 not available, using fp32 (will use more VRAM)")
        compute_dtype = torch.float32

    # ----------------------------------------------------------------
    # 2. Load model
    # ----------------------------------------------------------------
    log.info(f"\nLoading MoE model from {args.model_path}")
    model, tokenizer, config = load_moe_model(
        args.model_path, device="cpu", dtype=compute_dtype
    )

    # Enable gradient checkpointing
    # This trades ~30% more compute for ~60% less activation memory
    if args.gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            log.info("✓ Gradient checkpointing enabled (saves ~2-3 GB activations)")
        else:
            log.warning("Model does not support gradient_checkpointing_enable()")

    model.to(device)
    log_vram("model loaded")

    # Print parameter counts
    params = count_parameters(model)
    log.info(f"  Total params:     {format_num(params['total'])} ({params['total']/1e6:.1f}M)")
    log.info(f"  Trainable params: {format_num(params['trainable'])} ({params['trainable']/1e6:.1f}M)")

    # Identify MoE layers
    moe_layers = get_moe_layers(model)
    log.info(f"  MoE layers found: {len(moe_layers)} at indices {[idx for idx, _ in moe_layers]}")

    if not moe_layers:
        log.error("No MoE layers found in model. Is this a converted MoE model?")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 3. Load data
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
        drop_last=True,  # Avoid weird last-batch sizes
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
    # 4. Calculate training schedule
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
    log.info(f"  Max seq length:      {args.max_seq_length}")
    log.info(f"  Learning rate:       {args.learning_rate}")
    log.info(f"  Weight decay:        {args.weight_decay}")
    log.info(f"  Gradient clip:       {args.max_grad_norm}")
    log.info(f"  Balance loss α:      {args.balance_loss_weight}")
    log.info(f"  Router z-loss β:     {args.z_loss_weight}")
    log.info(f"  Estimated time:      {estimate_training_time(total_steps)}")
    log.info(f"{'─' * 40}")

    # ----------------------------------------------------------------
    # 5. Create optimizer
    # ----------------------------------------------------------------
    log.info("\nSetting up optimizer...")
    optimizer = create_optimizer_8bit(
        model,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.epsilon,
    )
    log_vram("optimizer created")

    # ----------------------------------------------------------------
    # 6. Create LR scheduler (cosine with warmup)
    # ----------------------------------------------------------------
    def lr_lambda(current_step: int) -> float:
        """Cosine decay with linear warmup."""
        if current_step < args.warmup_steps:
            return current_step / max(1, args.warmup_steps)
        progress = (current_step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----------------------------------------------------------------
    # 7. Resume from checkpoint (if exists)
    # ----------------------------------------------------------------
    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    if args.resume_from:
        from utils import load_checkpoint
        log.info(f"Resuming from {args.resume_from}")
        meta = load_checkpoint(model, optimizer, scheduler, args.resume_from)
        start_step = meta.get("step", 0)
        start_epoch = meta.get("epoch", 0)
        best_val_loss = meta.get("loss", float("inf"))
        log.info(f"  Resumed at step {start_step}, epoch {start_epoch}")

    # ----------------------------------------------------------------
    # 8. Training loop
    # ----------------------------------------------------------------
    model.train()
    reset_peak_vram()

    # Expert usage tracking
    num_routed = moe_layers[0][1].num_routed_experts
    tracker = ExpertUsageTracker(len(moe_layers), num_routed)

    # Training state
    global_step = start_step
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
        for epoch in range(start_epoch, args.num_epochs):
            epoch_loss = 0.0
            micro_step = 0

            for batch_idx, batch in enumerate(train_loader):
                # Move batch to GPU
                batch = {k: v.to(device) for k, v in batch.items()}

                # Forward pass with mixed precision
                with autocast("cuda", dtype=compute_dtype, enabled=use_bf16):
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    ce_loss = outputs.loss

                    # Auxiliary losses from MoE layers
                    # These prevent expert collapse and router instability
                    balance_loss, z_loss, aux_loss = compute_total_auxiliary_loss(
                        model,
                        alpha=args.balance_loss_weight,
                        beta=args.z_loss_weight,
                    )

                    # Total loss = cross-entropy + load_balance + z_loss
                    loss = ce_loss + aux_loss

                    # Scale for gradient accumulation
                    loss = loss / args.gradient_accumulation_steps

                # Backward pass (no GradScaler for bf16 — it doesn't need one)
                loss.backward()

                # Track losses (unscaled)
                running_loss += loss.item() * args.gradient_accumulation_steps
                running_ce_loss += ce_loss.item()
                running_bal_loss += balance_loss.item()
                running_z_loss += z_loss.item()

                # Update expert tracker
                update_expert_tracker(model, tracker)

                micro_step += 1

                # Optimizer step (every gradient_accumulation_steps)
                if micro_step % args.gradient_accumulation_steps == 0:
                    # Gradient clipping (prevents explosions, especially early in training)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    global_step += 1
                    avg_factor = args.logging_steps * args.gradient_accumulation_steps

                    # ---- Logging ----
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

                    # ---- Expert usage logging ----
                    if global_step % args.expert_log_steps == 0:
                        tracker.log_stats(global_step)
                        tracker.reset()

                    # ---- Validation ----
                    if global_step % args.eval_steps == 0:
                        val_loss = evaluate(model, val_loader, device, compute_dtype, use_bf16, args)
                        log.info(f"  ✦ Validation loss: {val_loss:.4f} (best: {best_val_loss:.4f})")

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                            # Save best model
                            save_checkpoint(
                                model, optimizer, scheduler,
                                step=global_step, epoch=epoch, loss=val_loss,
                                output_dir=os.path.join(args.output_dir, "best"),
                                is_best=True,
                            )
                        else:
                            patience_counter += 1
                            log.warning(
                                f"  Validation loss did not improve. "
                                f"Patience: {patience_counter}/{args.patience}"
                            )

                        # Early stopping
                        if patience_counter >= args.patience:
                            log.warning(
                                f"  Early stopping triggered at step {global_step} "
                                f"(patience={args.patience} reached)"
                            )
                            break

                        model.train()

                    # ---- Checkpoint ----
                    if global_step % args.save_steps == 0:
                        save_checkpoint(
                            model, optimizer, scheduler,
                            step=global_step, epoch=epoch, loss=running_loss,
                            output_dir=os.path.join(args.output_dir, f"checkpoint-{global_step}"),
                        )

                    # Check if we've reached total steps
                    if global_step >= total_steps:
                        break

            # End of epoch
            if patience_counter >= args.patience or global_step >= total_steps:
                break

            log.info(f"\n  ═══ Epoch {epoch + 1}/{args.num_epochs} complete ═══\n")

    except KeyboardInterrupt:
        log.warning("\nTraining interrupted by user!")
        log.info("Saving emergency checkpoint...")
        save_checkpoint(
            model, optimizer, scheduler,
            step=global_step, epoch=epoch, loss=running_loss,
            output_dir=os.path.join(args.output_dir, "interrupted"),
        )

    # ----------------------------------------------------------------
    # 9. Save final model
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

    # Save final model
    final_dir = os.path.join(args.output_dir, "final")
    save_model_final(model, tokenizer, config, final_dir)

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
    log.info(f"  ✓ Training log saved to {log_path}")

    log.info(f"\n  Final model: {final_dir}/")
    log.info(f"  Best model:  {os.path.join(args.output_dir, 'best')}/")
    log.info(f"\n  Next step: run train_stage2.py with --model-path {final_dir}")


# ============================================================================
# Validation
# ============================================================================


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype,
    use_bf16: bool,
    args,
) -> float:
    """
    Evaluate model on validation set. Returns average loss.
    """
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

                # Include auxiliary losses in validation too
                balance_loss, z_loss, aux_loss = compute_total_auxiliary_loss(
                    model,
                    alpha=args.balance_loss_weight,
                    beta=args.z_loss_weight,
                )
                loss = ce_loss + aux_loss

            total_loss += loss.item()
            total_steps += 1

    avg_loss = total_loss / max(total_steps, 1)
    return avg_loss


# ============================================================================
# CLI
# ============================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 1: Full fine-tuning of MoE model on Dataset A",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training with defaults from README-practical.md
  python train_stage1.py \\
      --model-path ./models/qwen-moe-0.5b \\
      --data-path training-data/final-training-data-v4.5-A/

  # Resume from checkpoint
  python train_stage1.py \\
      --model-path ./models/qwen-moe-0.5b \\
      --data-path training-data/final-training-data-v4.5-A/ \\
      --resume-from ./checkpoints/stage1/checkpoint-1000
""",
    )

    # Model & data
    p.add_argument("--model-path", type=str, required=True,
                    help="Path to converted MoE model (from convert_to_moe_v2.py)")
    p.add_argument("--data-path", type=str, required=True,
                    help="Path to training data (directory of json/jsonl files)")
    p.add_argument("--output-dir", type=str, default="./checkpoints/stage1",
                    help="Output directory for checkpoints (default: ./checkpoints/stage1)")
    p.add_argument("--resume-from", type=str, default=None,
                    help="Resume training from this checkpoint directory")

    # Training hyperparameters (defaults from README-practical.md §4)
    p.add_argument("--batch-size", type=int, default=2,
                    help="Micro batch size per step (default: 2, fits in 16GB with 8-bit AdamW)")
    p.add_argument("--gradient-accumulation-steps", type=int, default=8,
                    help="Gradient accumulation steps (default: 8, effective batch=16)")
    p.add_argument("--num-epochs", type=int, default=3,
                    help="Number of training epochs (default: 3)")
    p.add_argument("--learning-rate", type=float, default=2e-5,
                    help="Peak learning rate (default: 2e-5)")
    p.add_argument("--warmup-steps", type=int, default=100,
                    help="LR warmup steps (default: 100)")
    p.add_argument("--weight-decay", type=float, default=0.01,
                    help="Weight decay (default: 0.01)")
    p.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="Max gradient norm for clipping (default: 1.0)")
    p.add_argument("--max-seq-length", type=int, default=2048,
                    help="Max sequence length (default: 2048 — trades context for memory)")

    # Optimizer params
    p.add_argument("--beta1", type=float, default=0.9, help="AdamW β₁ (default: 0.9)")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW β₂ (default: 0.95)")
    p.add_argument("--epsilon", type=float, default=1e-8, help="AdamW ε (default: 1e-8)")

    # MoE-specific (from README-practical.md §4)
    p.add_argument("--balance-loss-weight", type=float, default=0.01,
                    help="Load balance loss coefficient α (default: 0.01)")
    p.add_argument("--z-loss-weight", type=float, default=0.001,
                    help="Router z-loss coefficient β (default: 0.001)")

    # Precision & memory
    p.add_argument("--bf16", action="store_true", default=True,
                    help="Use bf16 mixed precision (default: True, RDNA 3 native)")
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--gradient-checkpointing", action="store_true", default=True,
                    help="Enable gradient checkpointing (default: True, saves ~2-3 GB)")
    p.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")

    # Logging & saving
    p.add_argument("--logging-steps", type=int, default=10,
                    help="Log every N optimizer steps (default: 10)")
    p.add_argument("--eval-steps", type=int, default=100,
                    help="Evaluate every N optimizer steps (default: 100)")
    p.add_argument("--save-steps", type=int, default=500,
                    help="Save checkpoint every N optimizer steps (default: 500)")
    p.add_argument("--expert-log-steps", type=int, default=200,
                    help="Log expert usage every N steps (default: 200)")
    p.add_argument("--val-split", type=float, default=0.05,
                    help="Validation split fraction (default: 0.05 = 5%%)")

    # Early stopping
    p.add_argument("--patience", type=int, default=3,
                    help="Early stopping patience (validation checks without improvement, default: 3)")

    # Misc
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--num-workers", type=int, default=2,
                    help="DataLoader workers (default: 2)")

    return p.parse_args()


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    args = parse_args()
    train(args)
