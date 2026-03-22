# CHANGES.md — v1 → v2 Revision Summary

## Overview

The original README.md was a high-level sketch (~1,950 bytes). README-v2.md is a comprehensive training plan (~28,000 bytes) that transforms the draft into a document you could actually execute from.

---

## What Was Added

### 1. Architecture Depth
- **v1:** "8 experts, top-2, ~14B params" — one paragraph
- **v2:** Full table of base transformer config (hidden dim, GQA heads, RoPE θ, activation, normalization). Added **shared expert** design (following DeepSeek-MoE) to reduce expert redundancy. Explicit router architecture with code-level detail. Accurate parameter count (16.2B total, 4.8B active). Rationale for each decision.

### 2. Training Hyperparameters (Entirely New)
- **v1:** No LR, no optimizer, no schedule specified
- **v2:** Complete specification: AdamW (β₁=0.9, β₂=0.95), peak LR 3e-4, **Warmup-Stable-Decay (WSD)** schedule with visual diagram, gradient clipping at 1.0, weight decay 0.1, batch size rampup, bf16 mixed precision with fp32 router logits. Justified WSD over cosine annealing.

### 3. Loss Functions & Auxiliary Objectives (Entirely New)
- **v1:** "load-balancing auxiliary loss" mentioned in passing
- **v2:** Three explicit loss terms with mathematical formulas: cross-entropy, Switch Transformer load-balancing loss (with α=0.01), and ST-MoE router z-loss (with β=0.001). Health monitoring rules for when to adjust auxiliary loss weights.

### 4. Data Pipeline Depth
- **v1:** Rough category percentages
- **v2:** Specific sources per category. Added deduplication method (MinHash), quality filtering, tokenizer spec (128K BPE with special agentic tokens), sequence packing with attention masking, streaming dataloader. **Curriculum scheduling**: data mix shifts over training (more general early, more agentic later), with rationale.

### 5. Evaluation Framework (Major Expansion)
- **v1:** Listed 6 benchmarks in a bullet list
- **v2:** Three-tier evaluation framework:
  - **Tier 1:** 6 standard LM benchmarks with specific n-shot configs and numeric targets (calibrated against dense baselines)
  - **Tier 2:** 13 agentic benchmarks across 4 categories (tool use, planning, agent loops, self-correction), each with what-it-tests, metric, and target
  - **Tier 3:** Composite **Agentic-ness Score (AS)** formula — a single weighted, normalized tracking metric
  - Evaluation infrastructure: harness, compute budget, regression detection

### 6. Checkpointing & Disaster Recovery (Entirely New)
- **v1:** Not mentioned
- **v2:** Four checkpoint types (full, lightweight, milestone, pre-decay) with frequencies and retention policies. Storage tiers (local NVMe → S3 → cold storage). Checkpoint size estimates. **Five disaster recovery scenarios** with step-by-step procedures: GPU failure, node failure, training divergence, corrupted checkpoint, catastrophic storage loss. Checkpoint validation protocol (shard counts, SHA-256, dry-run load).

### 7. Expert Usage Monitoring & Visualization (Entirely New)
- **v1:** "Expert utilization analysis" — one bullet point
- **v2:** Two categories of metrics (per-step and per-checkpoint). **Four dashboard panels** with ASCII mockups: load balance bar chart, specialization heatmap (expert × data category), training dynamics over time, router entropy across layers. **Six alerting rules** with severity levels and specific action items.

### 8. Risk Mitigations (Major Expansion)
- **v1:** Three risks, one line each
- **v2:** **Seven risks**, each with:
  - Detection method
  - Prevention measures
  - Specific recovery procedures
  - Added risks: negative transfer from noisy agentic data, data pipeline stalls, evaluator drift / benchmark contamination, cost overrun with kill criteria

### 9. Infrastructure & Operations (Entirely New)
- **v1:** "8x A100 80GB, FSDP or DeepSpeed ZeRO-3"
- **v2:** Hardware table with cost estimates per phase (~$225K total). Full software stack (Megablocks, FSDP, StreamingDataset, W&B, Prometheus/Grafana). Parallelism strategy table (EP, DP, TP, PP). Operational runbook with launch command, health check cadence, on-call rotation.

### 10. Timeline (Expanded)
- **v1:** Four phases, no criteria
- **v2:** Seven phases with specific deliverables and **go/no-go criteria** at each gate. Intermediate milestones within pre-training (100B, 300B, 500B). **Kill criteria** — explicit conditions under which to stop training rather than burning money.

### 11. Open Questions (Entirely New)
- Seven unresolved research/engineering questions that should be discussed before execution: expert initialization strategy, optimal expert count, post-training expert surgery, router pre-training, context extension, inference optimization, and interaction with instruction tuning.

---

## What Was Preserved

- Original motivation and framing (intact, expanded)
- Core architecture choice (decoder-only, 8 experts, top-2 routing)
- Data categories (refined proportions and added sources)
- All three originally identified risks (expanded significantly)

## What Was Changed

- Total params: 14B → 16.2B (more accurate with shared expert + GQA)
- Active params: 3.5B → 4.8B (shared expert always active)
- Data mix: adjusted proportions and added curriculum scheduling
- Timeline: 10-12 weeks → ~11 weeks (similar, but with more granular milestones)

---

*Summary by Oracle 🔮 — March 21, 2026*

---

## Post-Implementation Fixes (March 22, 2026)

### 1. LoRALinear.weight Property Fix

**Problem:** Stage 2 training crashed when the MoE router tried to access `self.gate.weight.dtype` for fp32 routing, but the LoRA wrapper (`LoRALinear`) didn't expose a `.weight` attribute.

**Error:**
```
AttributeError: 'LoRALinear' object has no attribute 'weight'
```

**Fix:** Added `@property def weight` to `LoRALinear` class:
```python
@property
def weight(self):
    """Expose original weight for compatibility (e.g., router dtype access)."""
    return self.original.weight
```

**Impact:** Router can now access underlying linear layer's dtype through LoRA wrapper. Training proceeds normally.

### 2. Stage 2 Hyperparameter Adjustments

| Parameter | Planned | Actual | Rationale |
|---|---|---|---|
| Batch size (micro) | 4 | 1 | OOM at 4 with 1.23B MoE + LoRA |
| Gradient accumulation | 4 | 16 | Maintain effective batch = 16 |
| Sequence length | 2048 | 1024 | Memory safety margin |
| Peak learning rate | 1e-4 | 5e-6 | Gentler adaptation, prevent catastrophic forgetting |
| LoRA targets | q/k/v/o/gate/up/down | q/v/gate | Fewer adapters, reduced VRAM, focused on routing + attention |
| Trainable params | ~10M | ~34.3M | Router gates also get LoRA (required weight property fix) |

### 3. Dashboard Server Log Path Update

**Problem:** Dashboard was hardcoded to `/workspace/training.log` (Stage 1), showing old data after Stage 2 started.

**Fix:** Updated `dashboard_server.py` to point to `/workspace/stage2_live.log`.

### 4. Documentation Corrections

- **README-practical.md**: Updated Stage 2 table with actual values
- **README-practical.md**: Added LoRA implementation notes section explaining the weight property fix
- **README-practical.md**: Updated Stage 2 command example with actual working parameters
- **dashboard.html**: Changed header from "Stage 1" to "Stage 2: LoRA Fine-Tuning"

---

*Practical implementation validated on AMD RX 7600 XT 16GB, March 22, 2026*

