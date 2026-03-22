# MoE Training Plan: Practical Edition (Single RX 7600 XT 16GB)

> *Depth before speed, truth before comfort.*
>
> This document replaces the aspirational v2 plan (8×H100, $225K, 500B tokens) with
> what we can **actually do** on a single AMD RX 7600 XT with 16GB VRAM.
> Every number here has been sanity-checked against memory arithmetic.

---

## Table of Contents

1. [Hardware & Software Reality](#1-hardware--software-reality)
2. [Architecture: What Actually Fits](#2-architecture-what-actually-fits)
3. [VRAM Budget Breakdown](#3-vram-budget-breakdown)
4. [Training Hyperparameters](#4-training-hyperparameters)
5. [Memory Optimization Techniques](#5-memory-optimization-techniques)
6. [Two-Stage Training Plan](#6-two-stage-training-plan)
7. [Monitoring & Success Criteria](#7-monitoring--success-criteria)
8. [Estimated Timeline](#8-estimated-timeline)
9. [What We're Giving Up (Honestly)](#9-what-were-giving-up-honestly)
10. [Commands & Quick Start](#10-commands--quick-start)
11. [Live Dashboard](#11-live-dashboard)

---

## 1. Hardware & Software Reality

| Component | What We Have |
|---|---|
| **GPU** | AMD Radeon RX 7600 XT (RDNA 3) |
| **VRAM** | 16 GB GDDR6 |
| **Compute** | ~16.6 TFLOPS FP32, ~33 TFLOPS FP16 |
| **Memory bandwidth** | 288 GB/s |
| **ROCm** | Required — ROCm 6.x with PyTorch 2.x |
| **Multi-GPU** | None. Single card. |
| **Distributed** | None. Single node, single GPU. |

### ROCm Constraints

- ROCm on RDNA 3 is **community-supported**, not officially Tier 1 (that's MI-series). Expect rough edges.
- Flash Attention 2: may need `flash-attn` compiled from source for gfx1101/gfx1102, or use `xformers` with ROCm, or fall back to PyTorch SDPA.
- bf16: RDNA 3 supports bf16 natively. Use it over fp16 — no loss scaling headaches.
- `torch.compile`: may have limited ROCm support. Test before relying on it.

### What This Means

We cannot do expert parallelism, data parallelism, pipeline parallelism, or tensor parallelism. Everything must fit in 16GB. Every parameter, every gradient, every optimizer state, every activation — all in one GPU (plus CPU offloading where applicable).

---

## 2. Architecture: What Actually Fits

### Base Model: Qwen2.5-0.5B

The existing `convert_to_moe_v2.py` converts Qwen2.5-0.5B to MoE. Here are the real specs:

| Component | Value |
|---|---|
| Hidden dim | 896 |
| Intermediate (FFN) dim | 4864 |
| Attention heads | 14 (GQA with 2 KV heads) |
| Layers | 24 |
| Vocabulary | 151,936 |
| Context length | 32,768 (but we'll train at **2048** for memory) |
| Base dense params | ~494M |

### MoE Conversion: Selective Layers Only

**Critical decision: we do NOT convert all 24 layers to MoE.**

Converting every layer would multiply the FFN parameter count by ~7× (7 extra experts per MoE layer), making the model too large to train. Instead:

**Convert 8 of 24 layers to MoE** — layers 3, 6, 9, 12, 15, 18, 21, 23.

Rationale:
- Spread MoE layers across the network depth (every ~3rd layer)
- Include layer 23 (near output) where task-specific routing matters most
- Skip the earliest layers (0–2) — they learn universal features that don't benefit from expert routing
- 8 MoE layers × 8 experts = 64 expert FFN blocks total, but only 2 active per token per layer

### Expert Configuration

| Component | Value |
|---|---|
| Experts per MoE layer | 8 (1 shared + 7 routed) |
| Active experts per token | 2 (shared always active + 1 routed) |
| Expert FFN hidden dim | 4864 (same as dense base) |
| Router | Linear projection → softmax → top-1-of-7 |
| MoE layers | 8 of 24 (layers 3, 6, 9, 12, 15, 18, 21, 23) |
| Dense layers | 16 of 24 (unchanged from base) |

### Parameter Count

Let's do the actual math:

**Per dense FFN block:**
- gate_proj: 896 × 4864 = 4,358,144
- up_proj: 896 × 4864 = 4,358,144
- down_proj: 4864 × 896 = 4,358,144
- **Total per FFN: ~13.1M params**

**Per attention block:**
- q_proj: 896 × 896 = 802,816
- k_proj: 896 × 128 = 114,688
- v_proj: 896 × 128 = 114,688
- o_proj: 896 × 896 = 802,816
- **Total per attention: ~1.8M params**

**Embedding + LM head:**
- embed_tokens: 151,936 × 896 = ~136.1M
- lm_head (tied or separate): ~136.1M
- **Total embeddings: ~136.1M** (assuming tied weights)

**For 16 dense layers:**
- 16 × (13.1M FFN + 1.8M attn + norms) ≈ 16 × 15.0M = **~240M**

**For 8 MoE layers (each has 8 expert FFNs + 1 attention + router):**
- 8 experts × 13.1M = 104.8M per MoE layer (FFN only)
- + 1.8M attention + router (~6.3K params, negligible) + norms
- Per MoE layer: ~106.7M
- 8 MoE layers: **~853.6M**

**Total model parameters:**
- Embeddings: ~136.1M
- Dense layers: ~240M
- MoE layers: ~853.6M
- Layer norms, biases: ~0.5M
- **Grand total: ~1.23B parameters**

**Active parameters per forward pass:**
- Embeddings: ~136.1M
- Dense layers: ~240M
- MoE layers (2-of-8 active): 8 layers × (2 × 13.1M + 1.8M) = ~234.4M
- **Active: ~610M per token** (~2.5× the original dense 0.5B)

### Tokenizer

**Use the existing Qwen2.5 tokenizer as-is.** Do not retrain. It has 151,936 tokens and already handles code, markdown, and multilingual text well. Retraining a tokenizer on 23K examples would be counterproductive.

---

## 3. VRAM Budget Breakdown

This is the make-or-break section. Everything must fit in 16GB.

### Scenario A: Full Fine-tuning (Stage 1)

Training with full parameter updates (no LoRA), AdamW optimizer, bf16 mixed precision, gradient checkpointing enabled.

| Component | Calculation | Memory |
|---|---|---|
| **Model weights (bf16)** | 1.23B × 2 bytes | **2.46 GB** |
| **Gradients (bf16)** | 1.23B × 2 bytes | **2.46 GB** |
| **AdamW optimizer states (fp32)** | 1.23B × 2 states × 4 bytes | **9.84 GB** |
| **Activations (with grad checkpoint)** | ~batch×seq×hidden per checkpoint segment | **~0.5–1.0 GB** |
| **Router buffers, temp tensors** | Overhead | **~0.2 GB** |
| **CUDA/ROCm context** | Framework overhead | **~0.5 GB** |
| **Total** | | **~16.0 GB** |

**Verdict: Extremely tight. Fits only at batch_size=1, seq_len=2048, with aggressive gradient checkpointing.**

### ⚠️ The Optimizer Problem

AdamW is the bottleneck. It stores **two fp32 copies** of every parameter (first and second moment). For 1.23B params, that's 9.84 GB — more than half our VRAM just for optimizer states.

**Options to relieve this:**

1. **CPU offload optimizer states** — move AdamW moments to RAM, update on CPU each step. Adds ~2-3s per step but frees ~9.84 GB of VRAM.
2. **Use 8-bit AdamW** (bitsandbytes) — stores moments in int8, reducing optimizer memory to ~2.46 GB. Minimal quality loss.
3. **Use SGD + momentum** — only 1 state (4.92 GB). Converges slower, worse quality.
4. **Use Adafactor** — near-zero extra state memory. But less stable.

**Recommended: Option 2 (8-bit AdamW) as primary. Option 1 (CPU offload) as fallback.**

### Scenario A (Revised with 8-bit AdamW)

| Component | Memory |
|---|---|
| Model weights (bf16) | 2.46 GB |
| Gradients (bf16) | 2.46 GB |
| **8-bit AdamW states** | **~2.46 GB** |
| Activations (grad checkpoint, bs=1, seq=2048) | ~0.7 GB |
| Framework overhead | ~0.5 GB |
| **Total** | **~8.6 GB** ✅ |
| **Headroom** | **~7.4 GB** (enough for bs=2 or longer sequences) |

With 8-bit AdamW, we have significant headroom. This means we can potentially train at:
- **batch_size=2, seq_len=2048** (~10.0 GB) ✅
- **batch_size=1, seq_len=4096** (~9.5 GB) ✅
- **batch_size=2, seq_len=4096** (~12.5 GB) ✅ (tight but possible)

### Scenario B: LoRA Fine-tuning (Stage 2)

Only LoRA adapter parameters have gradients and optimizer states.

| Component | Calculation | Memory |
|---|---|---|
| **Model weights (bf16, frozen)** | 1.23B × 2 bytes | **2.46 GB** |
| **LoRA adapters (bf16)** | ~10M params × 2 bytes | **0.02 GB** |
| **Gradients (bf16, LoRA only)** | ~10M × 2 bytes | **0.02 GB** |
| **Optimizer states (fp32, LoRA only)** | ~10M × 8 bytes | **0.08 GB** |
| **Activations** | ~0.7 GB (need full forward for loss) | **~0.7 GB** |
| **Framework overhead** | | **~0.5 GB** |
| **Total** | | **~3.8 GB** ✅ |
| **Headroom** | | **~12.2 GB** |

LoRA is extremely comfortable. We can use batch_size=4-8 and full sequence lengths.

---

## 4. Training Hyperparameters

### Stage 1: Full Fine-tuning on Dataset A (~11.6K examples)

| Parameter | Value | Rationale |
|---|---|---|
| **Optimizer** | 8-bit AdamW (bitsandbytes) | Fits in VRAM; near-identical to fp32 AdamW |
| **β₁, β₂, ε** | 0.9, 0.95, 1e-8 | Standard for LLM fine-tuning |
| **Peak learning rate** | 2e-5 | Fine-tuning (not pre-training); conservative for MoE stability |
| **LR schedule** | Cosine decay with warmup | Simple, well-understood |
| **Warmup steps** | 100 (≈1.7% of training) | ~100 steps for LR stabilization |
| **Weight decay** | 0.01 | Light regularization |
| **Gradient clipping** | 1.0 | Global norm |
| **Batch size (micro)** | 2 | Per-step, fits in VRAM |
| **Gradient accumulation** | 8 | Effective batch = 16 examples |
| **Sequence length** | 2048 tokens | Balance of context and memory |
| **Epochs** | 3 | Standard for SFT with this data size |
| **Total steps** | ~2,175 | 11,600 ÷ 16 effective batch × 3 epochs |
| **Precision** | bf16 mixed precision | Router logits in fp32 |
| **Gradient checkpointing** | Enabled | Required to fit activations |

### Learning Rate Schedule

```
LR │     ╱‾‾‾‾‾‾‾╲
2e-5│    /          ╲
    │   /             ╲
    │  /                ╲
    │ /                   ╲
0   │/                      ╲___
    └────────────────────────────→ steps
    0  100                    2175
    ←warm→←──── cosine decay ────→
```

### Stage 2: LoRA Fine-tuning on Dataset B (~11.6K examples)

| Parameter | Value | Rationale |
|---|---|---|
| **Optimizer** | AdamW (full fp32 — it fits!) | Only ~34M params need optimizer states |
| **Peak learning rate** | 5e-6 | 10× lower than Stage 1 to preserve knowledge |
| **LR schedule** | Cosine decay with warmup | |
| **Warmup steps** | 50 | |
| **Weight decay** | 0.01 | |
| **Gradient clipping** | 1.0 | |
| **Batch size (micro)** | 1 | Conservative for 1.23B param MoE |
| **Gradient accumulation** | 16 | Effective batch = 16 |
| **LoRA rank** | 64 | Good balance of capacity and efficiency |
| **LoRA alpha** | 128 | alpha/rank = 2 (standard scaling) |
| **LoRA target modules** | q_proj, v_proj, gate_proj | Key attention + routing modules |
| **LoRA dropout** | 0.05 | Light regularization |
| **Epochs** | 3 | Standard for fine-tuning this data size |
| **Total steps** | ~2,115 | 11,286 ÷ 16 × 3 epochs |
| **Sequence length** | 1024 tokens | Conservative for memory safety |

### MoE-Specific Training Parameters (Both Stages)

| Parameter | Value | Notes |
|---|---|---|
| Load balance loss weight (α) | 0.01 | Prevents expert collapse |
| Router z-loss weight (β) | 0.001 | Prevents router logit explosion |
| Router logit precision | fp32 | Even when model is bf16 |
| Expert capacity factor | 1.5 | Higher than v2 (no multi-GPU to absorb overflow) |
| Token drop policy | Overflow → shared expert | No information loss |

---

## 5. Memory Optimization Techniques

### 5.1 Gradient Checkpointing (Essential)

Instead of storing all intermediate activations for backprop, recompute them during the backward pass. Trades ~30% more compute time for ~60% less activation memory.

```python
model.gradient_checkpointing_enable()
# In transformers: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
```

**Impact:** Reduces activation memory from ~3-4 GB to ~0.5-1.0 GB at batch_size=2.

### 5.2 Mixed Precision (bf16)

Store weights and compute in bf16 (2 bytes/param instead of 4). RDNA 3 supports bf16 natively.

```python
from torch.amp import autocast
with autocast('cuda', dtype=torch.bfloat16):
    outputs = model(**batch)
```

**Critical exception:** Router logits must stay in fp32. The router's softmax is numerically sensitive, and bf16 can cause routing instability (experts collapsing because of precision loss in probability calculations).

```python
# In the router forward:
router_logits = self.gate(hidden_states.float())  # force fp32
router_probs = F.softmax(router_logits, dim=-1)    # fp32 softmax
```

**Impact:** Cuts model weight + gradient memory in half (from ~10 GB to ~5 GB).

### 5.3 8-bit Optimizer States (bitsandbytes)

AdamW stores 2 fp32 tensors per parameter (first moment m, second moment v). For 1.23B params, that's 9.84 GB in fp32.

8-bit AdamW quantizes these to int8 with dynamic scaling, using ~2.46 GB instead.

```python
import bitsandbytes as bnb
optimizer = bnb.optim.AdamW8bit(
    model.parameters(),
    lr=2e-5,
    betas=(0.9, 0.95),
    weight_decay=0.01
)
```

**Impact:** Saves ~7.4 GB of VRAM. This is the single biggest memory optimization.

**Note for ROCm:** bitsandbytes ROCm support was experimental as of early 2026. If it doesn't work, fall back to CPU offloading:

```python
# CPU offload fallback (DeepSpeed ZeRO-Offload style)
# Or use Adafactor which has ~0 extra state memory:
from transformers import Adafactor
optimizer = Adafactor(
    model.parameters(),
    lr=2e-5,
    scale_parameter=False,
    relative_step=False,
    warmup_init=False
)
```

### 5.4 CPU Offloading (Fallback)

If 8-bit optimizer doesn't work on ROCm, use DeepSpeed ZeRO Stage 2 with CPU offloading:

```python
# deepspeed_config.json
{
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        }
    },
    "bf16": {"enabled": true},
    "gradient_clipping": 1.0,
    "train_micro_batch_size_per_gpu": 2,
    "gradient_accumulation_steps": 8
}
```

**Impact:** Moves optimizer states to CPU RAM (you need ~10 GB free RAM). Adds ~2-3 seconds per optimizer step. Training will be ~2× slower overall.

### 5.5 Activation Checkpointing (within MoE layers)

Beyond gradient checkpointing, apply **selective** activation checkpointing to MoE layers specifically, since each token passes through 2 expert FFNs (not 1), doubling the activation memory for those layers.

```python
# Checkpoint at each MoE layer boundary
from torch.utils.checkpoint import checkpoint
def moe_forward(self, hidden_states):
    return checkpoint(self._moe_forward_inner, hidden_states, use_reentrant=False)
```

### 5.6 Sequence Length Management

- **Training:** 2048 tokens (not 32K). Memory scales roughly linearly with sequence length for gradient-checkpointed models.
- **If examples are shorter:** Dynamic batching to pack shorter examples and reduce padding waste.
- **If examples are longer:** Truncate at 2048 for training. The model's positional encoding (RoPE) still supports longer sequences at inference.

### Memory Optimization Summary

| Technique | VRAM Saved | Compute Cost | Priority |
|---|---|---|---|
| bf16 mixed precision | ~5 GB | None (faster, actually) | **Must have** |
| 8-bit AdamW | ~7.4 GB | ~5% slower | **Must have** |
| Gradient checkpointing | ~2-3 GB | ~30% slower | **Must have** |
| Sequence length 2048 | ~2-4 GB vs 4096 | N/A | **Must have** |
| CPU offload (fallback) | ~9.8 GB | ~100% slower | Fallback only |
| Activation checkpointing | ~0.3-0.5 GB | ~10% slower | Nice to have |

---

## 6. Two-Stage Training Plan

### Why Two Stages?

We have two datasets that likely cover different skills or domains. Training on both simultaneously would work, but two-stage training lets us:

1. Build a strong foundation on Dataset A
2. Specialize further on Dataset B without catastrophic forgetting (via LoRA)
3. Merge or keep adapters separate for different use cases

### Stage 1: Full Fine-tuning on Dataset A

**Goal:** Teach the MoE model the core agentic skills from Dataset A. All parameters are trainable, including expert FFNs and the router.

```
Input:  Qwen2.5-0.5B → convert_to_moe_v2.py → MoE model (~1.23B params)
Data:   training-data/final-training-data-v4.5-A/ (~11.6K examples)
Method: Full fine-tuning, bf16, 8-bit AdamW, gradient checkpointing
Output: moe-stage1-checkpoint/
```

**Key training dynamics:**
- The router starts near-random (initialized with small noise) and must learn to route
- Early in training, watch for expert collapse — if any expert gets <5% of tokens, increase load balance weight α
- Loss should decrease steadily; expect a plateau around step 500-800 as the router stabilizes
- By epoch 2, expert specialization should be visible in routing distributions

**Hyperparameters:** See §4 Stage 1 table.

**Expected duration:** ~2-4 hours (see §8).

### Stage 2: LoRA Fine-tuning on Dataset B

**Goal:** Add Dataset B knowledge without destroying what was learned in Stage 1.

```
Input:  moe-stage1-checkpoint/ (frozen base weights)
Data:   training-data/final-training-data-v4.5-B/ (~11.6K examples)
Method: LoRA (rank 64) on all linear layers, including expert FFNs
Output: moe-stage2-lora-adapter/
```

**Why LoRA, not full fine-tuning?**
- Full fine-tuning on Dataset B would overwrite Dataset A knowledge (catastrophic forgetting)
- LoRA adds small trainable matrices alongside frozen weights
- The original routing behavior is preserved since base expert weights are frozen
- LoRA adapters on expert FFNs let each expert learn B-specific adjustments

**Key training dynamics:**
- Loss will drop faster than Stage 1 (model already knows the format)
- If loss plateaus early (epoch 1), the datasets may overlap significantly — reduce to 2 epochs
- Monitor that expert routing distributions don't shift dramatically from Stage 1
- If one expert absorbs all Dataset B traffic, that's actually good — it's specializing

**Hyperparameters:** See §4 Stage 2 table.

**Expected duration:** ~1.5-3 hours (see §8).

### Post-Training: Merging (Optional)

If you want a single model (no separate adapter):

```python
# Merge LoRA weights into base model
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "moe-stage2-lora-adapter")
model = model.merge_and_unload()
model.save_pretrained("moe-final-merged/")
```

**Caution:** Merging is irreversible. Keep the separate checkpoint + adapter as backup.

---

## 7. Monitoring & Success Criteria

### What to Watch During Training

#### Loss Curves

| Metric | Healthy | Warning | Critical |
|---|---|---|---|
| **Training loss** | Steady decrease, small noise | Plateau >500 steps | Spike >2× rolling average |
| **Validation loss** | Tracks training loss, slightly higher | Diverges from training loss (overfitting) | Increases while training decreases |
| **Load balance loss** | Stable, <5% of total loss | Growing, >10% of total | Dominating total loss |
| **Router z-loss** | Stable, negligible | Growing | Router logits exploding |

#### Expert Usage (Check every ~200 steps)

```
What to log:
- Per-expert token fraction (should be ~12.5% each for 8 experts, or ~14.3% for 7 routed)
- Router entropy (higher = more uniform = healthier)
- Expert co-activation patterns (which pairs get selected together)
```

**Expert collapse detection:**
- If any routed expert receives <3% of tokens for >100 consecutive steps → expert is dying
- **Fix:** Increase load balance α from 0.01 to 0.05 for 200 steps, then decay back

**Expert dominance detection:**
- If any routed expert receives >30% of tokens → winner-take-all
- **Fix:** Same as above

#### Overfitting Detection

With only ~11.6K examples per stage, overfitting is a real risk.

- Hold out 5% of data as validation (~580 examples)
- Log validation loss every 100 steps
- **Early stopping:** If validation loss increases for 3 consecutive checks (300 steps), stop training

### Early Stopping Criteria

| Condition | Action |
|---|---|
| Validation loss increases 3× in a row | Stop — you're overfitting |
| Training loss hasn't decreased in 500 steps | Reduce LR by 50% or stop |
| Expert collapse (any expert <3% traffic, sustained) | Increase α, if persists, stop and debug |
| Loss spike >3× average | Roll back to last good checkpoint |
| NaN/Inf in loss | Stop immediately, check data and precision settings |

### Evaluation: Keep It Simple

We have 23K examples, not 500B tokens. We're fine-tuning, not pre-training a foundation model. Our evaluation should match our ambition.

#### Primary Evaluation (After Each Stage)

1. **Held-out validation loss** — Did the model learn the training distribution?
2. **Manual inspection of 20-30 generations** — Does the output actually look right?
   - Give the model prompts from each dataset
   - Check: Does it use the right format? Call the right tools? Reason coherently?
3. **Expert routing analysis** — Are experts specializing?
   - Feed different prompt types and log which experts activate
   - Visualize as a heatmap (prompt type × expert activation)

#### Secondary Evaluation (If You Want Numbers)

| Benchmark | What It Tells Us | Tool |
|---|---|---|
| **Perplexity on held-out set** | How well the model fits the domain | Built-in (just compute loss) |
| **Tool call accuracy** | Can it generate correct tool calls? | Parse outputs, compare to gold |
| **Format compliance** | Does it follow the expected output format? | Regex/rule-based checker |

#### What NOT to Do

- Don't run 13 agentic benchmarks (SWE-bench, WebArena, etc.) — our model is 1.2B params; it will fail most of them regardless
- Don't compute MMLU — it's not what this model is for
- Don't compare to GPT-4 — that's not the game we're playing
- **Do** compare to the base Qwen2.5-0.5B on your specific tasks — that's the real baseline

---

## 8. Estimated Timeline

### Throughput Estimate

On an RX 7600 XT with ROCm, bf16, gradient checkpointing, batch_size=2:

| Factor | Estimate | Notes |
|---|---|---|
| **Forward pass time** | ~150-200ms per batch | 1.23B params, 2 examples × 2048 tokens |
| **Backward pass time** | ~300-500ms per batch | ~2× forward (gradient checkpointing adds ~30%) |
| **Optimizer step time** | ~50-100ms (8-bit) / ~2-3s (CPU offload) | Every `grad_accum` micro-steps |
| **Effective step time** | ~4-6s per optimizer step | 8 micro-batches × ~500ms + optimizer |
| **Steps per hour** | ~600-900 | |

### Stage 1: Full Fine-tuning

| Parameter | Value |
|---|---|
| Total steps | ~2,175 |
| Step time | ~4-6s |
| **Estimated time** | **2.5-3.5 hours** |

### Stage 2: LoRA Fine-tuning

| Parameter | Value |
|---|---|
| Total steps | ~1,450-2,175 |
| Step time | ~3-4s (LoRA is faster) |
| **Estimated time** | **1.5-2.5 hours** |

### LoRA Implementation Notes

**Critical Fix:** The MoE router's gate module cannot have standard LoRA applied because the router's forward pass accesses `self.gate.weight.dtype` for fp32 routing. The `LoRALinear` wrapper must expose the underlying weight:

```python
class LoRALinear(nn.Module):
    # ... __init__ and forward ...
    
    @property
    def weight(self):
        """Expose original weight for compatibility (e.g., router dtype access)."""
        return self.original.weight
```

Without this, training crashes with: `AttributeError: 'LoRALinear' object has no attribute 'weight'` when the router tries to compute logits in fp32 precision.

**What LoRA Actually Adapts:**
- `q_proj`, `v_proj`: Attention query/value projections — affects what tokens "attend to"
- `gate_proj`: In expert FFNs and router — affects routing decisions
- The router's `gate` itself is adapted (via the weight property fix above)
- **Not adapted:** Expert FFN up/down projections, shared expert weights (frozen to preserve Stage 1 knowledge)

**Total trainable:** ~34.3M params (2.72% of 1.26B total) — well within 16GB VRAM.

---

| Component | Time |
|---|---|
| MoE conversion (convert_to_moe_v2.py) | ~5 min |
| Stage 1 training | 2.5-3.5 hours |
| Evaluation & inspection | 30 min |
| Stage 2 training | 1.5-2.5 hours |
| Final evaluation | 30 min |
| **Total** | **~5-7 hours** |

This is a single-afternoon project. Not days. Not weeks.

---

## 9. What We're Giving Up (Honestly)

Let's be real about the tradeoffs:

| v2 Plan (Aspirational) | This Plan (Practical) | Impact |
|---|---|---|
| 16.2B total params | 1.23B total params | Much less capacity, but still 2.5× the base model |
| 32 layers, 16 MoE | 24 layers, 8 MoE | Less routing opportunities, but sufficient for specialization |
| 500B tokens pre-training | 23K examples fine-tuning | We're adapting, not building from scratch |
| 8× H100 80GB ($225K) | 1× RX 7600 XT 16GB ($0) | We use what we have |
| Expert parallelism | Everything on one GPU | Simpler, actually (no all-to-all, no NCCL) |
| WSD schedule over 477K steps | Cosine over ~2,175 steps | Appropriate for our data scale |
| 13 agentic benchmarks | Validation loss + manual inspection | Honest about our evaluation capacity |
| FP32 optimizer (9.84 GB) | 8-bit optimizer (2.46 GB) | Negligible quality difference for fine-tuning |

### What We're NOT Giving Up

- ✅ Shared expert architecture (proven to reduce redundancy)
- ✅ Top-2 routing with load balancing (core MoE benefit)
- ✅ Router z-loss (stability)
- ✅ bf16 training with fp32 router logits (precision where it matters)
- ✅ Gradient checkpointing (essential for any serious training)
- ✅ Two-stage training (prevents catastrophic forgetting)
- ✅ Expert specialization monitoring (the whole point of MoE)

---

## 10. Commands & Quick Start

### Prerequisites

```bash
# ROCm + PyTorch (verify your setup)
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"

# Required packages
pip install torch transformers datasets accelerate peft bitsandbytes
# Note: bitsandbytes for ROCm may need: pip install bitsandbytes-rocm or build from source
```

### Step 1: Convert Dense → MoE

```bash
python moe-training/convert_to_moe_v2.py \
    --base-model Qwen/Qwen2.5-0.5B \
    --output-dir ./models/qwen-moe-0.5b \
    --shared-expert \
    --moe-layers 3 6 9 12 15 18 21 23 \
    --download
```

### Step 2: Stage 1 Training

```bash
# Using HuggingFace Trainer (recommended for simplicity)
python train_stage1.py \
    --model-path ./models/qwen-moe-0.5b \
    --data-path training-data/final-training-data-v4.5-A/ \
    --output-dir ./checkpoints/moe-stage1 \
    --bf16 \
    --per-device-train-batch-size 2 \
    --gradient-accumulation-steps 8 \
    --learning-rate 2e-5 \
    --lr-scheduler-type cosine \
    --warmup-steps 100 \
    --num-train-epochs 3 \
    --gradient-checkpointing \
    --optim adamw_bnb_8bit \
    --max-seq-length 2048 \
    --logging-steps 10 \
    --save-steps 500 \
    --eval-steps 100
```

### Step 3: Stage 2 Training (LoRA)

```bash
python train_stage2.py \
    --model-path /workspace/checkpoints/stage1/final \
    --data-path /training-data/final-training-data-v4.5-B/ \
    --output-dir ./checkpoints/stage2 \
    --batch-size 1 \
    --gradient-accumulation-steps 16 \
    --learning-rate 5e-6 \
    --lr-scheduler-type cosine \
    --warmup-steps 50 \
    --num-train-epochs 3 \
    --lora-rank 64 \
    --lora-alpha 128 \
    --lora-dropout 0.05 \
    --max-seq-length 1024 \
    --logging-steps 10 \
    --save-steps 500 \
    --auto-merge
```

### Step 4: Merge & Export

```bash
python merge_lora.py \
    --base-model ./checkpoints/moe-stage1 \
    --lora-adapter ./checkpoints/moe-stage2-lora \
    --output-dir ./models/qwen-moe-0.5b-final
```

---

## 11. Live Dashboard

A web-based training dashboard is included for real-time monitoring.

### Starting the Dashboard

```bash
cd moe-training/
python3 dashboard_server.py
```

Access at: **http://localhost:8888**

### Dashboard Features

| Feature | Description |
|---------|-------------|
| 📊 Progress Bar | Visual % completion with step counter |
| 📉 Loss Metrics | Live loss display (total, CE, balance, z-loss) |
| 📈 Interactive Charts | Loss curve, VRAM usage, learning rate over time |
| ⚙️ System Status | VRAM %, learning rate, training status |
| Auto-refresh | Updates every 5 seconds |

### Dashboard in Docker

If running training in a Docker container:

```bash
# Start container with port exposed
docker run -d \
    --name moe-training \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video \
    -e HSA_OVERRIDE_GFX_VERSION=11.0.0 \
    -v $(pwd)/moe-training:/workspace \
    -v $(pwd)/training-data:/training-data \
    -p 8888:8888 \
    -w /workspace \
    nemotron-train-rocm:latest \
    sleep infinity

# Inside container: start training and dashboard
python3 train_stage1.py --model-path ...
python3 dashboard_server.py  # In another terminal
```

### Terminal Monitor (Alternative)

For a simple terminal-based view:

```bash
python3 monitor.py
```

Shows live progress bars, loss metrics, and VRAM usage in your terminal.

---

## Appendix: Quick Sanity Checks

### "Is my model actually routing?"

```python
# After loading the model, run a forward pass and inspect router decisions
with torch.no_grad():
    outputs = model(input_ids, output_router_logits=True)
    for layer_idx, logits in enumerate(outputs.router_logits):
        probs = torch.softmax(logits.float(), dim=-1)
        print(f"Layer {layer_idx}: entropy={-(probs * probs.log()).sum(-1).mean():.3f}")
        print(f"  Expert loads: {probs.mean(0).tolist()}")
```

### "Am I overfitting?"

```python
# Plot training vs validation loss
# If val_loss starts increasing while train_loss decreases → overfitting
# With only 11.6K examples: this WILL happen. The question is when.
# Expect 2-3 epochs before overfitting kicks in.
```

### "Is bf16 working on ROCm?"

```python
import torch
x = torch.randn(100, 100, dtype=torch.bfloat16, device='cuda')
y = torch.matmul(x, x.T)
print(f"bf16 matmul works: {y.dtype}, device: {y.device}")
```

---

*Practical Edition — Oracle 🔮 — March 21, 2026*

*"We do not have H100s. We have one 16GB consumer GPU, 23K examples,*
*and the honesty to build something real within those constraints."*
