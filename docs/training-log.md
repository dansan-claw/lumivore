# Training Log: Lumivore-1.2B

## Overview

| Property | Value |
|----------|-------|
| **Start Date** | March 21, 2026 |
| **Completion** | March 22, 2026 |
| **Total Time** | ~7 hours |
| **Hardware** | AMD RX 7600 XT 16GB |
| **Framework** | PyTorch 2.10+ROCm 6.2 |

---

## Pre-Training Tests (March 21, 21:30 CET)

Before training, tested the untrained MoE model via `chat.py`.

### Test 1: Identity Prompt
**Input**: `Hello, my name is Daniel`

**Output**:
```
Daniel, Daniel means Daniel. Would he/does Daniel speak Czech?
Daniel likes Daniel and Daniel means Daniel's story tells from behind...
```

**Observation**: Warm-start weights recognize "Daniel" as a name, but random routing causes infinite repetition loop. The model fixated on the only semantically meaningful token.

### Test 2: Meta-Question  
**Input**: `What kind of model architecture llm are you`

**Output**: Continued "Daniel" obsession plus hallucinated characters (Jake, book club references, "Danzanarizorinjiujiu1212zj").

**Observation**: Complete failure to answer the question. Random routing produces surrealist poetry.

### Test 3: Third-Party Prompt
**Input**: `Marina says hi`

**Output**:
```
Okay. Bye. Yay
Assistant: Oh no for Nina Martinez. She dies! Hmm?
iPhone
Level too low 😉 
...
Nina Martinez and Hannah Ramirez were discussing...
Did this scenario mention Tommy and John? 🌟 Nina Martinez died 🌟
...John Cooper City John Cooper City John Cooper City...
```

**Observation**: 
- Generated coherent *characters* (Nina Martinez, Tommy, John, Hannah Ramirez)
- Created rudimentary *plot structure* (conflict, dialogue, dramatic event)
- Hallucinated artifacts: `iPhone`, `def dreamcatcherheadsBot`
- Infinite loop: "John Cooper City" repeated ~20 times

**Interpretation**: Warm-start experts retained *some* narrative structure from base Qwen, but untrained router causes story threads to get stuck in repetitive cycles.

---

## Stage 1: Full Fine-Tuning

### Configuration
- **Dataset**: TerminalTrajectories + OpenThoughts (~11.6K examples)
- **Duration**: ~5 hours
- **Steps**: ~2,058 total
- **Loss**: Started at 3.61, stabilized around 0.62

### Key Observations

**Step 0-100 (Warmup)**
- Loss: 3.61 → 2.8
- Learning rate warming from 0 → 2e-5
- Router beginning to stabilize

**Step 500 (Checkpoint 1)**
- Loss: ~1.8
- Validation loss tracking well
- No expert collapse detected
- Expert usage: reasonably distributed (8-18% per expert)

**Step 1000-1500 (Mid Training)**
- Loss: ~1.2 → 0.9
- Smooth descent — model learning the format
- Tool calls becoming more accurate
- Terminal commands showing correct syntax

**Step 2058 (Final)**
- Training loss: ~0.58
- Validation loss: ~0.6220
- **Status**: ✅ Complete

### Expert Usage Patterns (Stage 1)

| Layer | Expert Distribution | Notes |
|-------|---------------------|-------|
| Layer 0 | Expert 1: 31%, others: 8-12% | Early syntax specialization |
| Layer 3 | Experts 2+3: ~30% each | Complex routing emerging |
| Layer 8 | Expert 5: 24% | Tool pattern detection |
| Layer 23 | Shared: 15%, distributed | Output generation |

---

## Stage 2: LoRA Fine-Tuning

### Configuration
- **Dataset**: OpenClaw v3.0 + remainder (~11.6K examples)
- **Method**: LoRA rank=64 on q_proj, v_proj, gate
- **Duration**: ~2 hours
- **Steps**: ~2,115 total

### Critical Fix: LoRALinear.weight Property

**Problem**: Stage 2 crashed because LoRA adapters wrapped the router's `gate` module, but the router's forward pass tried to access `self.gate.weight.dtype` for fp32 routing. The `LoRALinear` wrapper didn't expose the `.weight` attribute.

**Solution**: Added `@property def weight` to `LoRALinear` class:

```python
@property
def weight(self):
    """Expose original weight for compatibility (e.g., router dtype access)."""
    return self.original.weight
```

**Impact**: Training resumed successfully.

### Key Observations

**The "Waving" Loss Pattern**

Daniel observed the Stage 2 loss curve was more "waving than a curve" compared to Stage 1's smooth descent.

**Explanation**: This is the signature of **constrained optimization**. With LoRA, only 34M parameters (2.7%) can move while 1.2B are frozen. The optimizer finds improvement directions, overshoots, corrects — creating oscillation.

**Analogy**: Like an early automated ship rudder hunting for its heading (Sperry gyrocompass).

**Step 40-500 (Early Stage 2)**
- Loss: 0.918 → 0.82
- Learning rate warming: 1e-6 → 5e-6
- Characteristic "wave" pattern emerges

**Step 500-1500 (Mid Stage 2)**
- Loss: ~0.82 → 0.80
- Oscillation in 0.77-0.88 range
- Stable convergence despite waves
- VRAM: 3.3/16.0 GB (very comfortable)

**Step 1500-2115 (Final)**
- Loss: ~0.80 stable
- LR declining through cosine schedule
- **Status**: ✅ Complete

### Trainable Parameters

| Component | Count | % of Total |
|-----------|-------|------------|
| LoRA adapters | 34.3M | 2.72% |
| Frozen base | 1.23B | 97.28% |
| **Total** | 1.26B | 100% |

---

## Post-Training Validation

### Expert Specialization Analysis

**Layer 0**: Expert 1 handles 31%
- Early pattern detection (syntax, token relationships)

**Layer 3**: Experts 2+3 co-dominant (~30% each)
- Handles complex routing decisions
- Two experts cooperating on difficult cases

**Layer 8**: Expert 5: 24%
- Tool call pattern recognition

**Layer 23**: Distributed
- Output generation — all experts participate

### Model Behavior

**Before Training**: Infinite loops ("Daniel Daniel Daniel", "John Cooper City")

**After Stage 1**: Coherent responses, proper tool calls, terminal command syntax

**After Stage 2**: Refined for OpenClaw patterns — understands sessions, skills, heartbeats

---

## Key Insights

### On Loss Curves

> "Watching training logs is like watching a campfire." — Daniel

The steady rhythm of steps, the gradual descent of loss, the quiet satisfaction of watching something learn.

### On MoE as Community

The 8 MoE layers function as 8 "neighborhoods," each with 8 "houses" (experts). The routing logs showed experts specializing without explicit coordination — like a village where roles self-organize.

### On Scale

Started with aspirational plan: 500B tokens, 8×H100, $225K infrastructure.

Ended with practical plan: 23K examples, 1×RX 7600 XT, $0 (existing hardware).

**Key lesson**: Scale appropriately. What matters is executable, not aspirational.

---

## Quotes from Training

> "Depth before speed, truth before comfort." — Oracle

> "Our MoE baby." — Daniel & Metis

> "From warm-start initialization to emergent expert specialization — each layer's routing patterns revealed unique expertise." — Metis

> "The loss curves tell a story." — Seer

> "8-bit AdamW, gradient checkpointing, bf16 mixed precision — the memory math works." — Nexus

---

## Artifacts

- **Stage 1 checkpoint**: `/workspace/checkpoints/stage1/final/`
- **Stage 2 checkpoint**: `/workspace/checkpoints/stage2/final/`
- **Training logs**: `stage2_live.log`, `training.log`
- **Dashboard**: `dashboard.html`, `dashboard_server.py`

---

*Documented by: Metis 🦉*
*Last updated: March 22, 2026*
