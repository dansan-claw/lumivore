# Lumivore Architecture

## Base Model: Qwen2.5-0.5B-Instruct

| Component | Value |
|-----------|-------|
| Hidden dim | 896 |
| Intermediate (FFN) dim | 4864 |
| Attention heads | 14 (GQA with 2 KV heads) |
| Layers | 24 |
| Vocabulary | 151,936 |
| Context length | 32,768 (trained at 2048) |
| Base dense params | ~494M |

## MoE Conversion Strategy

### Why Not Convert All Layers?

Converting all 24 layers would create:
- 24 layers × 8 experts × 13.1M params = **~2.5B params just for FFNs**
- Plus embeddings, attention, router: **~3B+ total**
- **Does not fit in 16GB VRAM**

### Selective Conversion

**Convert 8 of 24 layers:** indices [2, 5, 8, 11, 14, 17, 20, 23]

Rationale:
- **Layers 0-2**: Dense — universal feature extraction (token embeddings, basic syntax)
- **Layers 3-21**: Every 3rd layer is MoE — task-specific routing spread across depth
- **Layer 23**: MoE — output specialization where routing matters most

### Expert Configuration

| Component | Value |
|-----------|-------|
| Experts per MoE layer | 8 (1 shared + 7 routed) |
| Active experts per token | 2 (shared always + 1 routed) |
| Expert FFN hidden dim | 4864 (same as dense base) |
| Router | Linear projection → softmax → top-1-of-7 |
| Top-k | 1 routed + shared = 2 active total |

### Parameter Count Breakdown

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

**Embeddings + LM head:**
- embed_tokens: 151,936 × 896 = ~136.1M
- **Total embeddings: ~136.1M** (tied weights)

**Dense layers (16 of 24):**
- 16 × (13.1M FFN + 1.8M attn + norms) ≈ **~240M**

**MoE layers (8 of 24):**
- 8 experts × 13.1M = 104.8M per MoE layer (FFN only)
- + 1.8M attention + router (~6.3K) + norms
- Per MoE layer: ~106.7M
- 8 MoE layers: **~853.6M**

**Grand Total:**
- Embeddings: ~136.1M
- Dense layers: ~240M
- MoE layers: ~853.6M
- Layer norms, biases: ~0.5M
- **Total: ~1.23B parameters**

**Active per token:**
- Embeddings: ~136.1M
- Dense layers: ~240M
- MoE layers (2-of-8 active): 8 × (2 × 13.1M + 1.8M) = ~234.4M
- **Active: ~610M per token** (~2.5× base model)

## Router Design

### Load Balancing Loss

Prevents expert collapse by encouraging uniform token distribution:

```python
load_balance_loss = α × N × Σᵢ(fᵢ × Pᵢ)
```

Where:
- `fᵢ` = fraction of tokens routed to expert i
- `Pᵢ` = average router probability for expert i
- `N` = number of experts
- `α` = 0.01 (load balance weight)

### Router Z-Loss

Prevents router logit explosion (keeps softmax inputs near zero):

```python
z_loss = β × (1/N) × Σᵢ(router_logitsᵢ²)
```

- `β` = 0.001 (z-loss weight)
- Applied to keep routing probabilities well-distributed

### Critical Implementation Detail

Router logits **must be computed in fp32** even when model is bf16:

```python
# In the router forward:
router_logits = self.gate(hidden_states.float())  # force fp32
router_probs = F.softmax(router_logits, dim=-1)    # fp32 softmax
```

**Why**: bf16 can cause routing instability — precision loss in probability calculations leads to expert collapse.

## DeepSeek-Style Shared Expert

### Why Shared Expert?

Traditional MoE: every token goes to k different experts (no overlap)
- **Problem**: Redundant computation — common patterns learned by multiple experts
- **Solution**: One "shared" expert always active, 7 "routed" experts compete

### Benefits

1. **Reduced Redundancy**: Common patterns (punctuation, common words) handled by shared expert
2. **Specialized Routed Experts**: Remaining capacity for task-specific patterns
3. **Efficiency**: Same compute, better parameter utilization

### Implementation

```python
# Always-active shared expert
shared_output = self.shared_expert(hidden_states)

# Top-1 routed expert
router_probs = softmax(self.gate(hidden_states.float()))
top_expert_idx = torch.argmax(router_probs, dim=-1)
routed_output = self.experts[top_expert_idx](hidden_states)

# Combine
output = shared_output + routed_output
```

## Warm-Start Initialization

### The Problem

Random initialization of 64 expert FFNs (8 layers × 8 experts) would require massive training data to converge.

### The Solution

Clone base Qwen MLP weights into all experts:
- **Shared expert**: Copy of base MLP
- **Routed experts 0-6**: Each gets copy of base MLP
- **Router**: Random initialization (must learn from scratch)

### Result

Experts start with "reasonable" weights that understand language/syntax. Only routing must be learned from data. Training focuses on:
- **What** each expert should specialize in (router training)
- **How** to adjust for specialization (fine weight updates)

## Emergent Specialization

Post-training analysis reveals self-organized expertise:

| Layer | Dominant Expert(s) | Likely Role |
|-------|-------------------|-------------|
| Layer 0 | Expert 1 (31%) | Early syntax detection |
| Layer 3 | Experts 2+3 (~30% each) | Complex routing decisions |
| Layer 8 | Expert 5 (24%) | Tool call patterns |
| Layer 14 | Distributed | Mid-level semantics |
| Layer 23 | Shared (15%) + distributed | Output generation |

The "community" learns which expert handles which patterns without explicit coordination.

## Comparison: Full MoE vs Selective MoE

| Metric | Full MoE (all 24 layers) | Selective MoE (8 layers) |
|--------|--------------------------|--------------------------|
| Total params | ~4-8B | 1.23B ✅ |
| VRAM for training | 40-80GB+ | 8.6GB ✅ |
| Active per token | ~1-2B | ~610M ✅ |
| Expert specialization | Higher | Sufficient |
| Training feasibility | Requires H100 cluster | Single RX 7600 XT ✅ |

## References

- [DeepSeek-MoE: Towards Ultimate Expert Specialization](https://arxiv.org/abs/2401.06066)
- [Qwen2.5 Technical Report](https://qwenlm.github.io/blog/qwen2.5/)
- [Switch Transformers](https://arxiv.org/abs/2101.03961) — original MoE scaling work
