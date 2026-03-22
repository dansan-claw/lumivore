#!/usr/bin/env python3
"""
evaluate.py — Evaluation for MoE training pipeline

From README-practical.md §7: "Keep It Simple"

We have 23K examples, not 500B tokens. Our evaluation matches our ambition:
  1. Perplexity on held-out examples
  2. Sample generations for manual inspection
  3. Expert routing analysis (which experts activate for which prompts)
  4. Comparison: base model vs Stage 1 vs Stage 2

What we DON'T do:
  - 13 agentic benchmarks (model is 1.2B params — it'll fail most)
  - MMLU (not what this model is for)
  - Compare to GPT-4 (different league)

What we DO:
  ✓ Compare to base Qwen2.5-0.5B on our specific tasks — the real baseline

Usage:
    # Evaluate Stage 1 model
    python evaluate.py \\
        --model-path ./checkpoints/stage1/final \\
        --data-path training-data/final-training-data-v4.5-A/ \\
        --output-dir ./eval_results/stage1

    # Compare base vs stage1 vs stage2
    python evaluate.py \\
        --model-path ./checkpoints/stage2/merged \\
        --base-model-path ./models/qwen-moe-0.5b \\
        --data-path training-data/final-training-data-v4.5-B/ \\
        --compare

    # Just generate samples (quick sanity check)
    python evaluate.py \\
        --model-path ./checkpoints/stage1/final \\
        --generate-only --num-samples 10

Oracle 🔮 — March 2026
"Depth before speed, truth before comfort."
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader

from utils import (
    DataCollatorWithPadding,
    ExpertUsageTracker,
    MoELayer,
    check_rocm,
    compute_total_auxiliary_loss,
    format_num,
    get_moe_layers,
    get_vram_usage,
    load_dataset,
    load_moe_model,
    log_vram,
    print_gpu_info,
    set_seed,
    setup_logging,
    update_expert_tracker,
)

log = setup_logging("evaluate")


# ============================================================================
# Perplexity Evaluation
# ============================================================================


def compute_perplexity(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    use_bf16: bool = True,
    max_batches: int = 0,
) -> Dict[str, float]:
    """
    Compute perplexity on a dataset.

    Perplexity = exp(average cross-entropy loss)

    Lower is better. A perplexity of 1.0 means the model perfectly predicts
    every next token. For a fine-tuned 1.2B model on domain data, expect
    perplexity in the range of 3-20 (lower after training).
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_batches = 0

    log.info("Computing perplexity...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches > 0 and batch_idx >= max_batches:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast("cuda", dtype=compute_dtype, enabled=use_bf16):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )

            # Count actual (non-padding) tokens
            num_tokens = (batch["labels"] != -100).sum().item()
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens
            total_batches += 1

            if (batch_idx + 1) % 50 == 0:
                running_ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
                log.info(f"  Batch {batch_idx + 1}: running perplexity = {running_ppl:.2f}")

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss)

    return {
        "perplexity": perplexity,
        "avg_loss": avg_loss,
        "total_tokens": total_tokens,
        "total_batches": total_batches,
    }


# ============================================================================
# Sample Generation
# ============================================================================

# Example prompts for manual inspection (Alpaca format)
DEFAULT_PROMPTS = [
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nExplain what a Mixture-of-Experts model is and why it's useful.\n\n### Response:\n",
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nWrite a Python function that reads a JSON file and returns the parsed data.\n\n### Response:\n",
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nWhat are the key differences between LoRA and full fine-tuning?\n\n### Response:\n",
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nDebug this Python code that has an off-by-one error:\n```python\ndef get_last_n(items, n):\n    return items[len(items)-n-1:]\n```\n\n### Response:\n",
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nSummarize the benefits and drawbacks of gradient checkpointing during training.\n\n### Response:\n",
]


def generate_samples(
    model: nn.Module,
    tokenizer,
    prompts: Optional[List[str]] = None,
    device: torch.device = torch.device("cuda"),
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    num_samples: int = 5,
) -> List[Dict[str, str]]:
    """
    Generate sample outputs for manual inspection.

    Returns list of {prompt, generated, full_text} dicts.
    """
    model.eval()

    if prompts is None:
        prompts = DEFAULT_PROMPTS[:num_samples]
    else:
        prompts = prompts[:num_samples]

    results = []
    log.info(f"Generating {len(prompts)} samples (max_tokens={max_new_tokens}, temp={temperature})...")

    for i, prompt in enumerate(prompts):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        results.append({
            "prompt": prompt,
            "generated": generated.strip(),
            "full_text": full_text,
            "input_tokens": input_len,
            "output_tokens": len(output_ids[0]) - input_len,
        })

        log.info(f"\n{'─' * 60}")
        log.info(f"  Sample {i + 1}/{len(prompts)}")
        log.info(f"{'─' * 60}")
        # Print prompt (truncated) and full generation
        prompt_preview = prompt[:200] + "..." if len(prompt) > 200 else prompt
        log.info(f"  Prompt: {prompt_preview}")
        log.info(f"  Generated ({results[-1]['output_tokens']} tokens):")
        for line in generated.strip().split("\n")[:20]:  # cap at 20 lines
            log.info(f"    {line}")

    return results


# ============================================================================
# Expert Routing Analysis
# ============================================================================


def analyze_expert_routing(
    model: nn.Module,
    tokenizer,
    dataloader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    use_bf16: bool = True,
    max_batches: int = 50,
) -> Dict:
    """
    Analyze expert routing patterns across the evaluation data.

    Returns per-layer statistics:
    - Token fraction per expert (should be ~uniform for healthy routing)
    - Routing entropy (higher = more diverse routing)
    - Expert pair co-activation frequency
    - Per-prompt-type routing patterns (if prompt types detectable)
    """
    model.eval()
    moe_layers = get_moe_layers(model)

    if not moe_layers:
        log.warning("No MoE layers found — routing analysis skipped")
        return {}

    num_moe = len(moe_layers)
    num_routed = moe_layers[0][1].num_routed_experts

    # Accumulators
    expert_counts = defaultdict(lambda: torch.zeros(num_routed))
    total_tokens = defaultdict(int)
    coactivation = defaultdict(lambda: torch.zeros(num_routed, num_routed))
    entropy_per_layer = defaultdict(list)

    log.info(f"Analyzing routing across {num_moe} MoE layers, {max_batches} batches...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast("cuda", dtype=compute_dtype, enabled=use_bf16):
                _ = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )

            # Collect routing decisions from each MoE layer
            for moe_idx, (layer_idx, moe_layer) in enumerate(moe_layers):
                if not hasattr(moe_layer, "_top_k_indices"):
                    continue

                indices = moe_layer._top_k_indices.detach().cpu()  # (tokens, top_k)
                logits = moe_layer._router_logits.detach().cpu()
                num_tokens_batch = indices.shape[0]
                total_tokens[moe_idx] += num_tokens_batch

                # Expert selection counts
                for k in range(indices.shape[1]):
                    for eidx in range(num_routed):
                        expert_counts[moe_idx][eidx] += (indices[:, k] == eidx).sum().item()

                # Co-activation: which expert pairs are selected together
                if indices.shape[1] >= 2:
                    for t in range(num_tokens_batch):
                        e1, e2 = indices[t, 0].item(), indices[t, 1].item()
                        if e1 != e2:  # different experts
                            coactivation[moe_idx][e1, e2] += 1
                            coactivation[moe_idx][e2, e1] += 1

                # Per-batch routing entropy
                probs = F.softmax(logits, dim=-1)
                batch_entropy = -(probs * torch.log(probs + 1e-10)).sum(-1).mean().item()
                max_entropy = math.log(num_routed)
                entropy_per_layer[moe_idx].append(batch_entropy / max_entropy)

    # Compile results
    results = {"num_moe_layers": num_moe, "num_routed_experts": num_routed, "layers": {}}

    for moe_idx in range(num_moe):
        layer_idx = moe_layers[moe_idx][0]
        total = total_tokens[moe_idx]

        if total == 0:
            continue

        fracs = (expert_counts[moe_idx] / total).tolist()
        avg_entropy = sum(entropy_per_layer[moe_idx]) / len(entropy_per_layer[moe_idx]) if entropy_per_layer[moe_idx] else 0

        # Detect issues
        min_frac = min(fracs)
        max_frac = max(fracs)
        issues = []
        for eidx, f in enumerate(fracs):
            if f < 0.03:
                issues.append(f"Expert {eidx}: {f:.1%} (COLLAPSED)")
            elif f > 0.30:
                issues.append(f"Expert {eidx}: {f:.1%} (DOMINANT)")

        # Top co-activation pairs
        coact = coactivation[moe_idx]
        coact_pairs = []
        for i in range(num_routed):
            for j in range(i + 1, num_routed):
                if coact[i, j] > 0:
                    coact_pairs.append((i, j, coact[i, j].item()))
        coact_pairs.sort(key=lambda x: x[2], reverse=True)

        layer_result = {
            "layer_idx": layer_idx,
            "total_tokens": total,
            "expert_fractions": fracs,
            "avg_normalized_entropy": avg_entropy,
            "min_fraction": min_frac,
            "max_fraction": max_frac,
            "issues": issues,
            "top_coactivation_pairs": [
                {"expert_a": a, "expert_b": b, "count": int(c)}
                for a, b, c in coact_pairs[:5]
            ],
        }
        results["layers"][f"moe_{moe_idx}"] = layer_result

        # Print summary
        frac_str = " ".join(f"E{i}:{f:.1%}" for i, f in enumerate(fracs))
        log.info(f"  Layer {layer_idx}: [{frac_str}] entropy={avg_entropy:.3f}")
        for issue in issues:
            log.warning(f"    ⚠ {issue}")

    return results


# ============================================================================
# Model Comparison
# ============================================================================


def compare_models(
    model_path: str,
    base_model_path: str,
    tokenizer,
    dataloader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype,
    use_bf16: bool,
    prompts: List[str],
    max_batches: int = 100,
) -> Dict:
    """
    Compare trained model vs base model on perplexity and sample outputs.

    This is the evaluation that actually matters — did training improve
    the model on our specific tasks?
    """
    log.info("=" * 64)
    log.info("  Model Comparison: Base vs Trained")
    log.info("=" * 64)

    results = {}

    # Evaluate trained model
    log.info("\n[Trained Model]")
    trained_model, _, _ = load_moe_model(model_path, device="cpu", dtype=compute_dtype)
    trained_model.to(device)
    trained_model.eval()

    trained_ppl = compute_perplexity(trained_model, dataloader, device, compute_dtype, use_bf16, max_batches)
    trained_samples = generate_samples(trained_model, tokenizer, prompts, device, num_samples=len(prompts))
    results["trained"] = {"perplexity": trained_ppl, "samples": trained_samples}

    log.info(f"  Trained perplexity: {trained_ppl['perplexity']:.2f}")

    # Free memory
    del trained_model
    torch.cuda.empty_cache()

    # Evaluate base model
    log.info("\n[Base Model]")
    base_model, _, _ = load_moe_model(base_model_path, device="cpu", dtype=compute_dtype)
    base_model.to(device)
    base_model.eval()

    base_ppl = compute_perplexity(base_model, dataloader, device, compute_dtype, use_bf16, max_batches)
    base_samples = generate_samples(base_model, tokenizer, prompts, device, num_samples=len(prompts))
    results["base"] = {"perplexity": base_ppl, "samples": base_samples}

    log.info(f"  Base perplexity: {base_ppl['perplexity']:.2f}")

    # Free memory
    del base_model
    torch.cuda.empty_cache()

    # Summary
    ppl_improvement = base_ppl["perplexity"] - trained_ppl["perplexity"]
    ppl_pct = (ppl_improvement / base_ppl["perplexity"]) * 100

    log.info(f"\n{'=' * 64}")
    log.info(f"  Comparison Summary")
    log.info(f"{'=' * 64}")
    log.info(f"  Base perplexity:      {base_ppl['perplexity']:.2f}")
    log.info(f"  Trained perplexity:   {trained_ppl['perplexity']:.2f}")
    log.info(f"  Improvement:          {ppl_improvement:.2f} ({ppl_pct:.1f}%)")
    log.info(f"{'=' * 64}")

    if trained_ppl["perplexity"] < base_ppl["perplexity"]:
        log.info("  ✓ Training improved the model!")
    else:
        log.warning("  ✗ Training did NOT improve perplexity — check for issues")

    results["summary"] = {
        "base_perplexity": base_ppl["perplexity"],
        "trained_perplexity": trained_ppl["perplexity"],
        "ppl_improvement": ppl_improvement,
        "ppl_improvement_pct": ppl_pct,
    }

    return results


# ============================================================================
# Main Evaluation Pipeline
# ============================================================================


def evaluate_model(args):
    """Run the full evaluation pipeline."""

    log.info("=" * 64)
    log.info("  MoE Model Evaluation")
    log.info("=" * 64)

    set_seed(args.seed)
    gpu_info = print_gpu_info()

    if not gpu_info["available"]:
        log.error("No GPU available. Exiting.")
        sys.exit(1)

    device = torch.device("cuda:0")
    use_bf16 = gpu_info["bf16_supported"] and args.bf16
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Load model
    log.info(f"\nLoading model from {args.model_path}")
    model, tokenizer, config = load_moe_model(args.model_path, device="cpu", dtype=compute_dtype)
    model.to(device)
    log_vram("model loaded")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {
        "model_path": args.model_path,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": vars(args),
    }

    # ── 1. Perplexity ──
    if not args.generate_only and args.data_path:
        log.info(f"\n{'─' * 40}")
        log.info("  1. Perplexity Evaluation")
        log.info(f"{'─' * 40}")

        _, val_dataset = load_dataset(
            args.data_path, tokenizer, max_length=args.max_seq_length,
            val_split=1.0,  # Use all data for eval
            seed=args.seed,
        )
        collator = DataCollatorWithPadding(tokenizer, max_length=args.max_seq_length)
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=2, pin_memory=True, collate_fn=collator,
        )

        ppl_results = compute_perplexity(
            model, val_loader, device, compute_dtype, use_bf16, args.max_eval_batches
        )
        all_results["perplexity"] = ppl_results
        log.info(f"  ✦ Perplexity: {ppl_results['perplexity']:.2f}")
        log.info(f"  ✦ Avg loss:   {ppl_results['avg_loss']:.4f}")

    # ── 2. Sample Generation ──
    log.info(f"\n{'─' * 40}")
    log.info("  2. Sample Generation")
    log.info(f"{'─' * 40}")

    # Load custom prompts if provided
    prompts = DEFAULT_PROMPTS
    if args.prompts_file:
        with open(args.prompts_file) as f:
            custom = json.load(f)
        if isinstance(custom, list):
            prompts = custom
        elif isinstance(custom, dict) and "prompts" in custom:
            prompts = custom["prompts"]
        log.info(f"  Loaded {len(prompts)} custom prompts from {args.prompts_file}")

    # Also extract prompts from eval data if available
    if args.data_path and not args.generate_only:
        data_prompts = _extract_prompts_from_data(args.data_path, num=5, seed=args.seed)
        prompts = prompts + data_prompts

    samples = generate_samples(
        model, tokenizer, prompts, device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        num_samples=args.num_samples,
    )
    all_results["samples"] = samples

    # ── 3. Expert Routing Analysis ──
    if not args.generate_only and args.data_path:
        log.info(f"\n{'─' * 40}")
        log.info("  3. Expert Routing Analysis")
        log.info(f"{'─' * 40}")

        routing_results = analyze_expert_routing(
            model, tokenizer, val_loader, device,
            compute_dtype, use_bf16, max_batches=args.routing_batches,
        )
        all_results["routing"] = routing_results

    # ── 4. Model Comparison ──
    if args.compare and args.base_model_path:
        log.info(f"\n{'─' * 40}")
        log.info("  4. Model Comparison")
        log.info(f"{'─' * 40}")

        # Free current model
        del model
        torch.cuda.empty_cache()

        compare_results = compare_models(
            args.model_path, args.base_model_path,
            tokenizer, val_loader, device, compute_dtype, use_bf16,
            prompts[:5], max_batches=args.max_eval_batches,
        )
        all_results["comparison"] = compare_results

    # ── Save Results ──
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    log.info(f"\n✓ Results saved to {results_path}")

    # Save samples as readable text
    samples_path = output_dir / "samples.txt"
    with open(samples_path, "w") as f:
        for i, s in enumerate(samples):
            f.write(f"{'=' * 60}\n")
            f.write(f"SAMPLE {i + 1}\n")
            f.write(f"{'=' * 60}\n\n")
            f.write(f"PROMPT:\n{s['prompt']}\n\n")
            f.write(f"GENERATED ({s['output_tokens']} tokens):\n{s['generated']}\n\n")
    log.info(f"✓ Sample outputs: {samples_path}")

    log.info(f"\n{'=' * 64}")
    log.info(f"  Evaluation Complete!")
    log.info(f"{'=' * 64}")

    return all_results


# ============================================================================
# Helpers
# ============================================================================


def _extract_prompts_from_data(data_path: str, num: int = 5, seed: int = 42) -> List[str]:
    """Extract a few prompts from the training data for evaluation."""
    import random

    data_path = Path(data_path)
    raw_data = []

    if data_path.is_dir():
        files = sorted(data_path.glob("*.json")) + sorted(data_path.glob("*.jsonl"))
        for f in files:
            with open(f) as fh:
                if f.suffix == ".jsonl":
                    for line in fh:
                        line = line.strip()
                        if line:
                            raw_data.append(json.loads(line))
                else:
                    content = json.load(fh)
                    if isinstance(content, list):
                        raw_data.extend(content)
    elif data_path.is_file():
        with open(data_path) as f:
            if data_path.suffix == ".jsonl":
                for line in f:
                    line = line.strip()
                    if line:
                        raw_data.append(json.loads(line))
            else:
                content = json.load(f)
                if isinstance(content, list):
                    raw_data = content

    if not raw_data:
        return []

    rng = random.Random(seed)
    rng.shuffle(raw_data)
    selected = raw_data[:num]

    prompts = []
    for ex in selected:
        if "instruction" in ex:
            inp = ex.get("input", "")
            if inp:
                prompt = (
                    f"Below is an instruction that describes a task, paired with an input "
                    f"that provides further context. Write a response that appropriately "
                    f"completes the request.\n\n### Instruction:\n{ex['instruction']}\n\n"
                    f"### Input:\n{inp}\n\n### Response:\n"
                )
            else:
                prompt = (
                    f"Below is an instruction that describes a task. "
                    f"Write a response that appropriately completes the request.\n\n"
                    f"### Instruction:\n{ex['instruction']}\n\n### Response:\n"
                )
            prompts.append(prompt)

    return prompts


# ============================================================================
# CLI
# ============================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate MoE model: perplexity, generation, routing analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full evaluation on Stage 1
  python evaluate.py \\
      --model-path ./checkpoints/stage1/final \\
      --data-path training-data/final-training-data-v4.5-A/

  # Quick generation check
  python evaluate.py \\
      --model-path ./checkpoints/stage1/final \\
      --generate-only --num-samples 10

  # Compare base vs trained
  python evaluate.py \\
      --model-path ./checkpoints/stage1/final \\
      --base-model-path ./models/qwen-moe-0.5b \\
      --data-path training-data/final-training-data-v4.5-A/ \\
      --compare
""",
    )

    # Model
    p.add_argument("--model-path", type=str, required=True,
                    help="Path to model to evaluate (base, stage1, or stage2)")
    p.add_argument("--base-model-path", type=str, default=None,
                    help="Path to base model for comparison (required with --compare)")

    # Data
    p.add_argument("--data-path", type=str, default=None,
                    help="Path to evaluation data (for perplexity and routing analysis)")
    p.add_argument("--prompts-file", type=str, default=None,
                    help="JSON file with custom prompts for generation")

    # Output
    p.add_argument("--output-dir", type=str, default="./eval_results",
                    help="Directory to save evaluation results")

    # Mode
    p.add_argument("--compare", action="store_true",
                    help="Compare trained model vs base model")
    p.add_argument("--generate-only", action="store_true",
                    help="Only generate samples (skip perplexity and routing)")

    # Generation parameters
    p.add_argument("--num-samples", type=int, default=5,
                    help="Number of samples to generate (default: 5)")
    p.add_argument("--max-new-tokens", type=int, default=256,
                    help="Max tokens to generate per sample (default: 256)")
    p.add_argument("--temperature", type=float, default=0.7,
                    help="Generation temperature (default: 0.7)")
    p.add_argument("--top-p", type=float, default=0.9,
                    help="Nucleus sampling p (default: 0.9)")

    # Evaluation parameters
    p.add_argument("--batch-size", type=int, default=4,
                    help="Eval batch size (default: 4)")
    p.add_argument("--max-seq-length", type=int, default=2048,
                    help="Max sequence length (default: 2048)")
    p.add_argument("--max-eval-batches", type=int, default=0,
                    help="Max batches for perplexity (0=all, default: 0)")
    p.add_argument("--routing-batches", type=int, default=50,
                    help="Batches for routing analysis (default: 50)")

    # Precision
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")

    # Misc
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    if args.compare and not args.base_model_path:
        p.error("--compare requires --base-model-path")
    if args.compare and not args.data_path:
        p.error("--compare requires --data-path (for perplexity comparison)")

    return args


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args)
