# MoE Training Plan v2: Agentic Expert Router

> *Depth before speed, truth before comfort.*

## Table of Contents

1. [Overview & Motivation](#1-overview--motivation)
2. [Architecture](#2-architecture)
3. [Data Pipeline](#3-data-pipeline)
4. [Training Configuration](#4-training-configuration)
5. [Loss Functions & Auxiliary Objectives](#5-loss-functions--auxiliary-objectives)
6. [Checkpointing & Disaster Recovery](#6-checkpointing--disaster-recovery)
7. [Evaluation Framework](#7-evaluation-framework)
8. [Expert Usage Monitoring & Visualization](#8-expert-usage-monitoring--visualization)
9. [Risk Mitigations](#9-risk-mitigations)
10. [Infrastructure & Operations](#10-infrastructure--operations)
11. [Timeline & Milestones](#11-timeline--milestones)
12. [Open Questions](#12-open-questions)

---

## 1. Overview & Motivation

### Goal

Train a sparse Mixture-of-Experts (MoE) transformer where individual experts develop specialization in distinct agentic capabilities: tool use, multi-step planning, code generation, retrieval-augmented reasoning, self-correction, and compositional problem decomposition.

### Why MoE for Agentic Models

| Property | Dense Model | Sparse MoE |
|---|---|---|
| Parameter efficiency | All params active per token | ~25% active per token |
| Skill specialization | Distributed across all layers | Can concentrate in experts |
| Post-training flexibility | Fine-tune everything | Potentially fine-tune individual experts |
| Interpretability | Opaque | Router decisions are observable |
| Scaling trajectory | Linear compute growth | Sublinear compute growth |

The hypothesis: agentic tasks naturally decompose into distinct cognitive modes (plan → retrieve → code → verify → correct). A MoE architecture can learn to route between these modes more efficiently than a dense model of equivalent active parameter count.

### Non-Goals

- We are **not** building a multi-agent system (single model, multiple experts within it)
- We are **not** assuming experts map 1:1 to human-labeled skill categories (the router learns its own decomposition)
- We are **not** targeting real-time inference in v1 (batch throughput is the priority)

---

## 2. Architecture

### Base Configuration

| Component | Specification |
|---|---|
| Architecture | Decoder-only transformer (Llama-3 style) |
| Hidden dim | 4096 |
| Num attention heads | 32 (GQA with 8 KV heads) |
| Num layers | 32 |
| Context length | 8192 tokens (Phase 1), 32768 (Phase 2 via RoPE scaling) |
| Vocabulary | 128K tokens (BPE, trained on our data mix) |
| Positional encoding | RoPE (θ = 500,000) |
| Normalization | RMSNorm (pre-norm) |
| Activation | SwiGLU |
| Attention | Flash Attention 2 |

### MoE Configuration

| Component | Specification |
|---|---|
| MoE layer placement | Every other transformer block (layers 1, 3, 5, ..., 31 → 16 MoE layers) |
| Experts per MoE layer | 8 |
| Active experts per token | 2 (top-k routing) |
| Expert FFN hidden dim | 7168 (same as dense FFN equivalent) |
| Router | Learned linear projection → softmax over experts |
| Expert parallelism | Each expert on its own GPU shard (EP=8) |
| Shared expert | 1 shared expert always active (à la DeepSeek-MoE) + 2 routed |
| **Total parameters** | ~16.2B |
| **Active parameters** | ~4.8B per token (shared expert + 2 routed + attention + embeddings) |

### Why a Shared Expert

Following DeepSeek-MoE and JetMoE findings: a single always-on shared expert captures common knowledge (syntax, grammar, basic reasoning), freeing routed experts to develop genuine specialization rather than all learning the same foundation. This measurably reduces expert redundancy.

### Router Architecture

```
router_logits = linear(hidden_states)  # (batch*seq, num_experts)
router_probs = softmax(router_logits)
top_k_probs, top_k_indices = topk(router_probs, k=2)
top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)  # renormalize
```

We use **softmax-then-topk** (not sigmoid gating) for stable probability distributions, with renormalization after selection.

**Router z-loss** (from ST-MoE) applied to prevent logit drift:
```
L_z = (1/N) * sum(log(sum(exp(router_logits))))^2
```

---

## 3. Data Pipeline

### Data Mix

| Category | Proportion | Sources | Tokens (of 500B) |
|---|---|---|---|
| General text | 35% | FineWeb-Edu, RedPajama-v2, Wikipedia | 175B |
| Code | 20% | The Stack v2, StarCoder-data (deduped) | 100B |
| Tool-use traces | 15% | ToolBench, API-Bank, Gorilla, synthetic tool traces | 75B |
| Planning & reasoning | 12% | GSM8K-CoT (augmented), MATH, PRM800K, synthetic plans | 60B |
| Multi-turn agent logs | 10% | SWE-bench trajectories, WebArena traces, synthetic agent loops | 50B |
| Retrieval-augmented | 8% | RAG-formatted QA, KILT, Natural Questions w/ passages | 40B |

### Data Processing

1. **Deduplication:** MinHash (n-gram=5, threshold=0.8) within each category, then cross-category near-dedup
2. **Quality filtering:** Perplexity filter (trained on curated subset), URL blocklist, language detection (>95% English for v1)
3. **Tokenizer:** BPE trained on proportional sample of the mix, 128K vocab with special tokens for tool calls, plan markers, retrieval blocks
4. **Format standardization:** All agentic data converted to a common format:
   ```
   <|system|>...<|user|>...<|assistant|>...<|tool_call|>...<|tool_result|>...<|assistant|>...
   ```
5. **Packing:** Sequences packed to max context length with attention masking at document boundaries (no cross-document attention)
6. **Streaming:** Data served via streaming dataloader with on-the-fly tokenization (no full materialization)

### Data Mix Scheduling

Not all data proportions are held constant. We follow a curriculum:

| Phase | Tokens | Mix Adjustment |
|---|---|---|
| 0–100B | Standard proportions | Baseline mix |
| 100–300B | +5% code, +3% tool-use, −8% general | Upweight structured data |
| 300–500B | +5% agent logs, +3% planning, −8% general | Push agentic specialization |

Rationale: early training builds general language competence; later training biases toward agentic skills once the foundation is stable.

---

## 4. Training Configuration

### Core Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| **Optimizer** | AdamW | β₁=0.9, β₂=0.95, ε=1e-8 |
| **Peak learning rate** | 3e-4 | |
| **LR schedule** | Warmup-stable-decay (WSD) | See below |
| **Warmup steps** | 2000 | Linear warmup from 0 to peak |
| **Stable phase** | Steps 2000 → 380,000 | Constant at peak LR |
| **Decay phase** | Steps 380,000 → 477,000 | Cosine decay to 3e-5 (10% of peak) |
| **Total steps** | ~477,000 | At global batch = ~1M tokens/step |
| **Weight decay** | 0.1 | Applied to all non-bias, non-norm params |
| **Gradient clipping** | 1.0 | Global norm clipping |
| **Batch size rampup** | 256 → 1024 sequences | Over first 2000 steps |
| **Global batch size (steady state)** | 1024 sequences × 8192 tokens = ~8.4M tokens/step | |
| **Precision** | bf16 mixed precision | Router logits computed in fp32 |
| **Dropout** | 0.0 | Not used (following scaling law findings) |

### LR Schedule Detail (Warmup-Stable-Decay)

```
WSD Schedule:

LR │  ┌─────────────────────────────────────────────────┐
3e-4│  │                                                 │╲
    │  │              Stable Phase                       │  ╲
    │ /│                                                 │    ╲
    │/ │                                                 │      ╲
3e-5│  │                                                 │        ╲___
    └──┴─────────────────────────────────────────────────┴────────────→
       0    2K                                        380K    477K  steps
       ←warm→←──────────── stable ──────────────────→←─ decay ─→
```

**Why WSD over cosine?** Recent findings (MiniCPM, DeepSeek-v2) show WSD achieves equivalent final loss with simpler tuning. The stable phase makes it easy to decide when to start decaying based on loss curves, and the model is usable at any point during the stable phase (useful for checkpointing experiments).

### Router-Specific Training Details

| Parameter | Value | Notes |
|---|---|---|
| Router LR multiplier | 1.0× | Same as base (following Mixtral findings) |
| Router logit precision | fp32 | Prevent bf16 routing instability |
| Expert capacity factor | 1.25 | Buffer above perfect balance |
| Token drop policy | Overflow tokens go to shared expert | No information loss |
| Load balance loss weight (α) | 0.01 | See §5 |
| Router z-loss weight (β) | 0.001 | See §5 |

### Parallelism Strategy

| Dimension | Strategy |
|---|---|
| Expert Parallelism (EP) | 8-way (one expert per GPU within a node) |
| Data Parallelism (DP) | FSDP across nodes |
| Tensor Parallelism (TP) | None in v1 (attention fits on single GPU) |
| Pipeline Parallelism (PP) | None in v1 |
| Communication | NCCL, all-to-all for expert dispatch |

**Minimum hardware:** 1 node of 8× A100/H100 80GB for EP=8. Scale DP across additional nodes.

**Target hardware:** 4 nodes × 8× H100 80GB = 32 GPUs. EP=8 within node, DP=4 across nodes.

---

## 5. Loss Functions & Auxiliary Objectives

### Primary Loss

Standard cross-entropy (next-token prediction):

```
L_CE = -(1/N) Σ log P(t_i | t_{<i})
```

### Auxiliary Loss: Load Balancing

Encourages uniform expert utilization. From Switch Transformer:

```
L_balance = α · N_experts · Σ_i (f_i · p_i)

where:
  f_i = fraction of tokens routed to expert i
  p_i = mean router probability for expert i
  α = 0.01
```

This penalizes the joint condition of an expert being both frequently selected AND having high router probability, preventing winner-take-all dynamics.

### Auxiliary Loss: Router Z-Loss

Prevents router logits from growing unbounded (from ST-MoE):

```
L_z = β · (1/N) · Σ (log Σ_j exp(r_j))²

where:
  r_j = router logits for expert j
  β = 0.001
```

### Total Loss

```
L_total = L_CE + L_balance + L_z
```

### Monitoring Auxiliary Loss Health

- If `L_balance` contributes >5% of total loss → reduce α (experts being over-regularized)
- If expert utilization variance (coefficient of variation) > 0.5 despite `L_balance` → increase α
- If router logit magnitudes exceed ±10 → increase β

---

## 6. Checkpointing & Disaster Recovery

### Checkpoint Strategy

| Type | Frequency | Retention | Contents |
|---|---|---|---|
| **Full checkpoint** | Every 5,000 steps (~42B tokens) | Keep all | Model weights, optimizer states, LR scheduler, dataloader state, RNG states, router stats |
| **Lightweight checkpoint** | Every 1,000 steps | Rolling window of 5 | Model weights only (for eval/analysis) |
| **Milestone checkpoint** | At 100B, 200B, 300B, 400B, 500B tokens | Permanent | Full checkpoint + eval results + router heatmaps |
| **Pre-decay checkpoint** | Step 380,000 (before LR decay starts) | Permanent | Full — allows re-running decay with different schedules |

### Storage

- **Primary:** Local NVMe on training nodes (fast resume)
- **Secondary:** Object storage (S3/GCS) — async upload after every full checkpoint
- **Tertiary:** Cold storage for milestone checkpoints (Glacier/Archive)

### Checkpoint Size Estimate

| Component | Size (bf16, 16.2B params) |
|---|---|
| Model weights | ~32 GB |
| Optimizer states (AdamW: 2 moments) | ~96 GB (fp32 moments) |
| Other (scheduler, RNG, metadata) | ~1 GB |
| **Full checkpoint total** | ~129 GB |
| **Lightweight checkpoint** | ~32 GB |

### Disaster Recovery Procedures

**Scenario 1: Single GPU failure**
1. Job auto-restarts from latest full checkpoint (torchrun elastic)
2. Dataloader state ensures no data repetition
3. Expected downtime: 10–30 minutes

**Scenario 2: Node failure**
1. Redistribute EP across remaining nodes (requires EP reconfiguration) or replace node
2. Resume from latest S3 checkpoint
3. Expected downtime: 1–4 hours

**Scenario 3: Training divergence (loss spike)**
1. Automated alert triggers at >2× rolling average loss
2. Roll back to last known-good checkpoint (typically 1,000–5,000 steps back)
3. Resume with:
   - 50% learning rate for 500 steps (stabilization period)
   - Skip suspected bad data batch (log batch indices at each checkpoint)
4. If divergence recurs: reduce LR permanently, inspect data

**Scenario 4: Corrupted checkpoint**
1. Checkpoints include SHA-256 hashes per shard
2. Fall back to previous full checkpoint
3. If multiple corrupted: restore from S3 secondary
4. Worst case: resume from nearest milestone checkpoint (up to ~100B tokens lost)

**Scenario 5: Catastrophic loss (all local storage gone)**
1. Restore latest S3 checkpoint
2. Re-seed RNG states from checkpoint
3. Resume training on new hardware

### Checkpoint Validation

After every full checkpoint save:
1. Verify shard count matches expected parallelism config
2. Verify SHA-256 of each shard
3. Dry-run load on a separate process (catch deserialization errors immediately)
4. Log checkpoint metadata to a persistent database (step, loss, timestamp, hash)

---

## 7. Evaluation Framework

### Tier 1: Standard LM Benchmarks (Sanity Checks)

Run every 50B tokens:

| Benchmark | Metric | Dense-3.5B Target | Our Target (4.8B active) |
|---|---|---|---|
| MMLU (5-shot) | Accuracy | ~55% | ≥58% |
| HumanEval (pass@1) | Pass rate | ~25% | ≥30% |
| GSM8K (8-shot CoT) | Accuracy | ~45% | ≥50% |
| HellaSwag (10-shot) | Accuracy | ~72% | ≥75% |
| ARC-Challenge (25-shot) | Accuracy | ~45% | ≥48% |
| TriviaQA (5-shot) | Exact match | ~55% | ≥58% |

"Dense-3.5B Target" = expected performance of a dense model with our active parameter count. We should beat this due to total parameter advantage.

### Tier 2: Agentic Benchmarks (Core Evaluation)

Run at milestone checkpoints (100B, 200B, ..., 500B tokens):

#### 2a. Tool Use

| Benchmark | What it Tests | Metric | Target |
|---|---|---|---|
| **ToolBench** (subset) | API selection & argument generation | Pass rate | ≥45% |
| **API-Bank** (Level 1-3) | Single→multi-tool→chained tool use | Level-wise accuracy | L1≥70%, L2≥50%, L3≥35% |
| **BFCL v2** (Berkeley Function Calling) | Function calling accuracy, hallucination | AST accuracy, hallucination rate | ≥55% acc, <10% hallucination |
| **τ-bench** | Tool-augmented task completion | Success rate | ≥40% |

#### 2b. Planning & Reasoning

| Benchmark | What it Tests | Metric | Target |
|---|---|---|---|
| **SWE-bench Lite** | Real-world code repair from issue → patch | Resolve rate | ≥10% |
| **PlanBench** | Multi-step plan generation & validation | Plan validity rate | ≥55% |
| **ALFWorld** | Embodied agent planning in text environments | Task completion | ≥50% |
| **Blocksworld** (PDDL) | Classical planning via LLM | Plan correctness | ≥40% |

#### 2c. Multi-Turn Agent Loops

| Benchmark | What it Tests | Metric | Target |
|---|---|---|---|
| **WebArena** | Web navigation & task completion | Task success rate | ≥8% |
| **AgentBench** (subset) | OS, DB, web, game agent tasks | Composite score | ≥25th percentile of GPT-3.5 |
| **MINT** | Multi-turn interactions with tools | Success rate | ≥40% |

#### 2d. Self-Correction

| Benchmark | What it Tests | Metric | Target |
|---|---|---|---|
| **Reflexion eval set** | Iterative self-refinement | Improvement-over-baseline | ≥15% lift on HumanEval after 3 retries |
| **Self-Debug** | Bug localization & fix from execution feedback | Fix rate | ≥30% |
| **Custom: Error Recovery** | Given tool error → recover and complete task | Recovery rate | ≥50% |

### Tier 3: Composite Agentic Score

We define a **weighted composite "Agentic-ness Score" (AS)**:

```
AS = 0.25 × ToolUse_norm + 0.25 × Planning_norm + 0.25 × AgentLoop_norm + 0.15 × SelfCorrect_norm + 0.10 × StandardLM_norm

where X_norm = (score - random_baseline) / (SOTA - random_baseline)
```

This normalizes each category to [0, 1] relative to known baselines and gives us a single tracking metric across training.

**Target AS:** ≥0.35 at 500B tokens (roughly competitive with fine-tuned 7B dense models on agentic tasks).

### Evaluation Infrastructure

- **Harness:** LM-Eval-Harness for Tier 1; custom harness wrapping agent benchmarks for Tier 2
- **Compute budget:** Reserve 1 node (8 GPUs) for evaluation; run in parallel with training
- **Results storage:** JSON + Weights & Biases experiment tracking
- **Regression detection:** Alert if any Tier 1 benchmark drops >3% absolute between checkpoints

---

## 8. Expert Usage Monitoring & Visualization

### What to Track

#### Per-Step Metrics (logged every step)

1. **Expert load fractions:** `f_i` = tokens routed to expert i / total tokens (per layer)
2. **Router entropy:** `H = -Σ p_i log p_i` (higher = more uniform routing)
3. **Expert co-activation matrix:** How often expert pairs are jointly selected (top-2)
4. **Router confidence:** Mean max router probability per token
5. **Token drop rate:** Fraction of tokens exceeding expert capacity

#### Per-Checkpoint Metrics (logged at every eval)

1. **Expert specialization by data category:**
   - For each eval category (code, tool-use, planning, etc.), record expert utilization distribution
   - Visualize as heatmap: rows = experts, columns = data categories, cell = activation frequency
2. **Expert contribution analysis:**
   - Ablation: zero out each expert and measure performance drop per benchmark
   - Run at milestone checkpoints only (expensive)
3. **Router decision clustering:**
   - t-SNE/UMAP of router logit vectors colored by token type (code token, natural language, tool call, etc.)
   - Reveals whether the router has learned meaningful clusters

### Visualization Dashboard

Built with **Weights & Biases** (or **TensorBoard** fallback):

#### Panel 1: Expert Load Balance (Live)
```
Expert Load Distribution (Layer 7, Step 150,000)
─────────────────────────────────────────────────
E0 ████████████████████░░  12.8%  (shared, always active)
E1 ██████████████░░░░░░░░  11.2%
E2 ████████████░░░░░░░░░░  10.5%
E3 ████████████████░░░░░░  12.1%
E4 ███████████████░░░░░░░  11.8%
E5 █████████████░░░░░░░░░  10.9%
E6 ████████████████░░░░░░  12.3%
E7 ██████████████████░░░░  13.4%  ← slightly hot
     Ideal: 12.5% each (excluding shared)
     CV: 0.08 (healthy < 0.2)
```

#### Panel 2: Expert Specialization Heatmap

```
              Code  Tool-Use  Planning  Retrieval  General  Math
Expert 0 (S)  ███   ███       ███       ███        ███      ███   ← shared (uniform)
Expert 1      █░░   ████      █░░       ██░        █░░      █░░   ← tool specialist?
Expert 2      ████  █░░       ██░       █░░        █░░      ████  ← code+math?
Expert 3      █░░   █░░       ████      ███        ██░      █░░   ← planning?
...
```

#### Panel 3: Training Dynamics Over Time

- Line chart: expert utilization per layer over training steps
- Alerts flagged: expert collapse events, load imbalance spikes
- Loss decomposition: `L_CE`, `L_balance`, `L_z` plotted separately

#### Panel 4: Router Entropy Across Layers

```
Layer   Entropy (higher = more uniform)
  1     ████████████████████ 2.85 / 3.0
  3     ██████████████████░░ 2.71
  5     █████████████████░░░ 2.65
  ...
  31    ████████████░░░░░░░░ 2.20  ← deeper layers more specialized (expected)
```

### Alerting Rules

| Condition | Severity | Action |
|---|---|---|
| Any routed expert gets <5% of tokens (sustained 500+ steps) | 🔴 Critical | Pause & investigate (potential expert death) |
| Any routed expert gets >25% of tokens (sustained 500+ steps) | 🟡 Warning | Increase `α` by 50% |
| Router entropy drops below 1.5 (any layer) | 🔴 Critical | Likely expert collapse; rollback + increase `α` |
| Token drop rate exceeds 10% | 🟡 Warning | Increase capacity factor |
| `L_balance` exceeds 10% of `L_total` | 🟡 Warning | Reduce `α` |
| Loss spike >2× rolling 1000-step average | 🔴 Critical | Trigger divergence recovery (§6) |

---

## 9. Risk Mitigations

### Risk 1: Expert Collapse

**What:** One or more experts receive near-zero traffic and stop learning, while others absorb their load.

**Detection:** Expert load monitoring (§8), entropy tracking.

**Prevention:**
- Load balancing auxiliary loss (§5) with tuned α
- Shared expert absorbs common-knowledge load, reducing pressure on routed experts
- Router z-loss prevents logit saturation
- Capacity factor 1.25 prevents overflow-induced neglect

**Recovery:**
1. Re-initialize dead expert weights from a living expert + noise (σ=0.01)
2. Reset optimizer states for re-initialized expert
3. Temporarily increase α to 0.05 for 2,000 steps
4. If persistent: switch to hash-based routing for affected layer (forces uniform load) for 5,000 steps, then revert

### Risk 2: Router Instability

**What:** Router oscillates rapidly, assigning tokens to different experts each step, preventing specialization.

**Detection:** High variance in expert assignments for identical/similar inputs across consecutive steps.

**Prevention:**
- fp32 router logits (prevents bf16 precision issues)
- Router z-loss constrains logit magnitude
- Warmup period with higher α (0.05 for first 5,000 steps, then anneal to 0.01)

**Recovery:**
1. Increase z-loss weight β temporarily
2. Add router logit clipping (±5) as emergency stabilization
3. If persistent: add exponential moving average to router weights (momentum 0.99)

### Risk 3: Negative Transfer from Data Mix

**What:** Agentic data (tool traces, agent logs) is noisier than clean text. High proportions early in training degrade general capability.

**Detection:** Tier 1 benchmark regression despite continued training.

**Prevention:**
- Curriculum scheduling (§3): agentic data proportion increases over training
- Quality filtering with strict thresholds on agentic data
- Monitor Tier 1 benchmarks at every lightweight checkpoint

**Recovery:**
1. Temporarily revert to higher general-text proportion
2. Re-filter flagged data batches
3. Continue from pre-regression checkpoint

### Risk 4: GPU Memory / Communication Bottlenecks

**What:** Expert parallelism all-to-all communication becomes a bottleneck at scale.

**Detection:** GPU utilization monitoring; MFU (model FLOPs utilization) tracking.

**Prevention:**
- All-to-all restricted to intra-node NVLink (EP=8 within single node)
- Capacity factor limits max tokens per expert per batch
- Overlap all-to-all with attention computation

**Mitigation:**
1. Profile with PyTorch Profiler / NSight at start of training
2. If MFU < 40%: investigate communication overlap, reduce capacity factor
3. Switch to expert-choice routing (Megablocks) if token-choice proves too expensive

### Risk 5: Data Pipeline Stalls

**What:** Dataloader can't keep up with training throughput, causing GPU idle time.

**Prevention:**
- Pre-tokenized data stored on NVMe
- Multi-worker dataloader (num_workers=8 per GPU)
- Prefetch factor = 4
- Monitor dataloader throughput as training metric

**Recovery:**
1. Fall back to pre-packed data (no on-the-fly packing)
2. Reduce batch size temporarily
3. Add more dataloader nodes

### Risk 6: Evaluator Drift / Benchmark Contamination

**What:** Evaluation benchmarks may be present in training data, inflating results.

**Prevention:**
- Decontamination: 13-gram overlap detection between eval sets and training data
- Hold out a private "canary" eval set created from fresh tasks (not published anywhere)
- Track canary set alongside public benchmarks — divergence signals contamination

### Risk 7: Cost Overrun

**What:** Training takes longer or costs more than estimated.

**Prevention:**
- Scaling law extrapolation: train small MoE (1B total, 300M active) on 10B tokens first to validate loss curve
- Kill criteria: if loss at 50B tokens is >15% above scaling law prediction, stop and debug
- Budget cap: set hard cloud spend limit with alerts at 50%, 75%, 90%

---

## 10. Infrastructure & Operations

### Hardware Requirements

| Phase | Hardware | Duration | Cost Estimate |
|---|---|---|---|
| Scaling law validation | 1× 8×A100-80GB node | 3 days | ~$3,000 |
| Main pre-training | 4× 8×H100-80GB nodes | 30 days | ~$200,000 |
| Evaluation (parallel) | 1× 8×A100-80GB node | Continuous | ~$20,000 |
| **Total estimate** | | | **~$225,000** |

### Software Stack

| Component | Choice |
|---|---|
| Framework | PyTorch 2.3+ with torch.compile |
| MoE implementation | Megablocks (GPU-optimized MoE kernels) or fairseq MoE |
| Distributed training | torchrun + FSDP (data parallelism) + custom EP |
| Data loading | Mosaic StreamingDataset or custom streaming |
| Experiment tracking | Weights & Biases |
| Monitoring | Prometheus + Grafana for GPU/network metrics |
| Alerting | PagerDuty / Slack integration from W&B alerts |
| Checkpointing | torch.distributed.checkpoint (async) |

### Operational Runbook

1. **Training launch:** `torchrun --nproc_per_node=8 --nnodes=4 --rdzv_backend=c10d train.py --config configs/moe_v2.yaml`
2. **Health check cadence:** Every 6 hours, review loss curves + expert load dashboard
3. **On-call rotation:** At least one engineer monitors training per 12h shift during critical phases
4. **Communication:** #moe-training Slack channel for alerts, decisions, and logs

---

## 11. Timeline & Milestones

| Phase | Duration | Deliverables | Go/No-Go Criteria |
|---|---|---|---|
| **P0: Infrastructure** | 2 weeks | Data pipeline, tokenizer, training harness, monitoring dashboard | Can tokenize + stream full data mix at target throughput |
| **P1: Scaling Law Run** | 1 week | Small MoE (1B) trained on 10B tokens, loss curves, expert behavior analysis | Loss tracks expected scaling; no expert collapse |
| **P2: Architecture Validation** | 1 week | Full-size model initialized, single-batch forward+backward passes profiled | MFU ≥ 40%, memory fits, all-to-all latency acceptable |
| **P3: Pre-training** | 5 weeks | Model trained on 500B tokens | Loss curve matches scaling prediction ±10% |
| **P3a: Checkpoint 100B** | (within P3) | Milestone eval | Tier 1 benchmarks within 90% of dense-equivalent target |
| **P3b: Checkpoint 300B** | (within P3) | Milestone eval + expert specialization report | Measurable expert specialization (CV > 0.3 in heatmap) |
| **P3c: Final 500B** | (within P3) | Full eval suite | AS ≥ 0.35; Tier 1 targets met |
| **P4: Post-Training Analysis** | 2 weeks | Expert ablation study, routing analysis, final report | Understand what each expert learned |
| **Total** | **~11 weeks** | | |

### Kill Criteria (Stop Training If...)

- Loss at 50B tokens exceeds scaling law prediction by >15%
- Expert collapse in >3 layers despite mitigation attempts
- MFU drops below 30% and cannot be resolved
- Budget reaches 90% of cap before reaching 300B tokens

---

## 12. Open Questions

1. **Expert initialization:** Initialize all experts identically (rely on load-balance noise to differentiate) or seed different experts with weights from models pre-trained on different data mixes?

2. **Expert count:** 8 was chosen for hardware convenience (EP=8 on 8-GPU node). Would 16 or 32 finer-grained experts (with top-4 routing) yield better specialization? Scaling law run should test this.

3. **Post-training expert surgery:** Can we replace/fine-tune individual experts after pre-training (e.g., swap in a code expert fine-tuned on newer code data)? What's the impact on router behavior?

4. **Router pre-training:** Should the router see a curriculum of explicitly labeled data categories early in training (supervised routing) before switching to learned routing?

5. **Context length extension:** RoPE scaling to 32K in Phase 2 — do we need to re-train the router for longer contexts, or does it transfer?

6. **Inference optimization:** Top-2 routing means we need both selected experts loaded. What's the inference latency vs. a dense model? Is expert offloading viable for single-GPU inference?

7. **Instruction tuning:** How does SFT/RLHF interact with MoE routing? Does instruction tuning collapse expert specialization?

---

*v2 — Oracle 🔮 — March 21, 2026*
*"The goal is not to train a model that can do everything. It is to train a model that knows which part of itself to use."*
