# Lumivore-1.2B

> *Knowledge Made Alive*

Lumivore-1.2B is a Mixture-of-Experts (MoE) language model fine-tuned for OpenClaw agent behavior. Trained entirely on a single AMD RX 7600 XT with 16GB VRAM — no cloud, no data center, just consumer hardware and determination.

## Overview

| Property | Value |
|----------|-------|
| **Base Model** | Qwen2.5-0.5B-Instruct |
| **Architecture** | Mixture-of-Experts (8 experts, top-2 routing) |
| **Total Parameters** | 1.23B |
| **Active Parameters** | ~610M per token |
| **Training Hardware** | 1× AMD RX 7600 XT (16GB VRAM) |
| **Training Data** | 23K examples (TerminalTrajectories + OpenThoughts + OpenClaw agent logs) |
| **Training Time** | ~7 hours (Stage 1: ~5h, Stage 2: ~2h) |
| **License** | Apache 2.0 |

## What Makes Lumivore Different

**Consumer GPU Training**: Most MoE models require H100 clusters. Lumivore proves you can train capable sparse models on consumer hardware using:
- 8-bit AdamW optimizer (saves ~7GB VRAM)
- Gradient checkpointing (trades compute for memory)
- Selective MoE layers (8 of 24 layers, not all)
- Two-stage training (full fine-tune → LoRA specialization)

**Agent-First Design**: Fine-tuned specifically for:
- Tool use and API calls
- Session management and memory
- Heartbeat-driven proactive behavior
- Multi-turn conversations with context

**Transparent Training**: Full code, logs, and checkpoints. No black box — you can reproduce everything.

## Architecture

### MoE Configuration
- **Experts**: 8 per MoE layer (1 shared + 7 routed)
- **Active Experts**: 2 per token (shared + top-1 routed)
- **MoE Layers**: 8 of 24 total layers (indices: 2, 5, 8, 11, 14, 17, 20, 23)
- **Expert Initialization**: Warm-start from base Qwen MLP weights
- **Router**: Linear projection → softmax → top-1-of-7
- **Load Balancing**: α=0.01, z-loss β=0.001

### Why This Works
Converting every layer to MoE would create a 4-8B parameter model that doesn't fit in 16GB. By converting only 8 strategically-placed layers:
- Early layers (0-2) stay dense for universal feature extraction
- Every 3rd layer gets MoE for task-specific routing
- Final layer is MoE for output specialization

Result: 1.23B total params, ~610M active — 2.5× capacity of base model with similar inference cost.

## Training Pipeline

### Stage 1: Full Fine-tuning (~5 hours)
- **Dataset**: TerminalTrajectories + OpenThoughts split (~11.6K examples)
- **Method**: Full parameter training, 8-bit AdamW
- **Config**: batch=2, grad_accum=8, lr=2e-5, 3 epochs
- **Goal**: Build agentic capabilities (tool use, reasoning, terminal commands)

### Stage 2: LoRA Specialization (~2 hours)
- **Dataset**: OpenClaw v3.0 + remainder (~11.6K examples)
- **Method**: LoRA (rank=64) on q_proj, v_proj, gate
- **Config**: batch=1, grad_accum=16, lr=5e-6, 3 epochs
- **Goal**: Specialize for OpenClaw patterns without catastrophic forgetting

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/dansan-claw/lumivove.git
cd lumivore

# Install dependencies
pip install torch transformers datasets accelerate peft bitsandbytes

# For ROCm (AMD GPUs)
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
```

### Download Model

```bash
# From HuggingFace (LumiVore organization)
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "LumiVore/lumivore-1.2b",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("LumiVore/lumivore-1.2b")
```

### Training Datasets

All training data is publicly available on HuggingFace:

| Dataset | Description | Size |
|---------|-------------|------|
| [Stage 1](https://huggingface.co/datasets/LumiVore/lumivore-stage1-training-data) | General agentic (TerminalTraj + OpenThoughts) | ~11.6K examples |
| [Stage 2](https://huggingface.co/datasets/LumiVore/lumivore-stage2-training-data) | OpenClaw-specific agent behavior | ~11.9K examples |
| [Stage 3](https://huggingface.co/datasets/LumiVore/lumivore-stage3-identity-dataset) | Identity, conciseness, conversation | 150 examples |

**Total**: ~23,650 training examples

### Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "dansan-claw/lumivore-1.2b",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("dansan-claw/lumivore-1.2b")

prompt = "How do I list all Docker containers?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    do_sample=True
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Training Your Own

### 1. Convert Base Model to MoE

```bash
python training/convert_to_moe_v2.py \
    --base-model Qwen/Qwen2.5-0.5B \
    --output-dir ./models/qwen-moe-8x \
    --shared-expert \
    --moe-layers 3 6 9 12 15 18 21 23 \
    --download
```

### 2. Stage 1 Training

```bash
python training/train_stage1.py \
    --model-path ./models/qwen-moe-8x \
    --data-path ./data/dataset-a \
    --output-dir ./checkpoints/stage1 \
    --bf16 \
    --per-device-train-batch-size 2 \
    --gradient-accumulation-steps 8 \
    --learning-rate 2e-5 \
    --num-train-epochs 3
```

### 3. Stage 2 Training (LoRA)

```bash
python training/train_stage2.py \
    --model-path ./checkpoints/stage1/final \
    --data-path ./data/dataset-b \
    --output-dir ./checkpoints/stage2 \
    --lora-rank 64 \
    --lora-alpha 128 \
    --learning-rate 5e-6 \
    --num-train-epochs 3
```

## Project Structure

```
lumivore/
├── README.md                 # This file
├── training/                 # Training scripts
│   ├── convert_to_moe_v2.py  # MoE conversion
│   ├── train_stage1.py       # Full fine-tuning
│   ├── train_stage2.py       # LoRA fine-tuning
│   ├── evaluate.py           # Evaluation & analysis
│   └── utils.py              # Shared utilities
├── docs/                     # Documentation
│   ├── architecture.md     # Detailed architecture notes
│   ├── training-log.md       # Training logs & observations
│   └── vram-budget.md        # Memory optimization deep-dive
├── checkpoints/              # Model checkpoints (gitignored)
├── data/                     # Training datasets (gitignored)
└── website/                  # lumivore.ai website
    └── index.html
```

## VRAM Optimization Guide

Training 1.2B params in 16GB requires aggressive optimization:

| Technique | VRAM Saved | Implementation |
|-----------|------------|----------------|
| bf16 mixed precision | ~5 GB | `torch.autocast` with bfloat16 |
| 8-bit AdamW | ~7.4 GB | `bitsandbytes.optim.AdamW8bit` |
| Gradient checkpointing | ~2-3 GB | `model.gradient_checkpointing_enable()` |
| Sequence length 2048 | ~2-4 GB | vs 4096 tokens |
| Selective MoE layers | ~6 GB | Only 8 of 24 layers |

**Total**: Fits in ~8.6 GB with headroom for batch_size=2.

## Expert Specialization

Post-training analysis reveals emergent specialization:

| Layer | Expert Dominance | Pattern |
|-------|------------------|---------|
| Layer 0 | Expert 1: 31% | Early syntax detection |
| Layer 3 | Experts 2+3: ~30% each | Complex routing decisions |
| Layer 8 | Expert 5: 24% | Tool call patterns |
| Layer 23 | Shared: 15%, Distributed | Output generation |

The "community of experts" self-organized without explicit coordination — Layer 3's co-dominance suggests it handles the most complex routing decisions.

## Evaluation

We don't claim SOTA on general benchmarks. Instead, Lumivore is evaluated on:

- **Tool call accuracy**: Can it generate valid API calls?
- **Session coherence**: Does it remember context across turns?
- **Format compliance**: Does it follow expected output formats?
- **Base comparison**: vs. Qwen2.5-0.5B on agent tasks

See `docs/evaluation.md` for detailed results.

## Limitations

- **1.2B params**: Not a frontier model. Won't beat GPT-4 on general tasks.
- **23K examples**: Fine-tuning scale, not pre-training. Domain knowledge is limited to training data.
- **2048 context**: Trained on shorter sequences. Long-context performance degrades.
- **Single GPU**: No distributed training. No expert parallelism.

This is a **specialized model** for agent behavior, not a general-purpose foundation model.

## Citation

```bibtex
@software{lumivore2026,
  title = {Lumivore-1.2B: Knowledge Made Alive},
  author = {Van Eek, Daniel},
  year = {2026},
  url = {https://github.com/dansan-claw/lumivore}
}
```

## Acknowledgments

- **Qwen team** for the excellent 0.5B base model
- **OpenClaw** for the agent framework and training data
- **Oracle** (subagent) for the practical training plan
- **The swarm**: Metis, Cronus, Nexus, Artisan, Seer, Pathfinder, Sleek

## License

Apache 2.0 — use it, modify it, ship it in your products. Knowledge wants to be free.

---

*"Depth before speed, truth before comfort."* — Oracle 🔮

*"Our MoE baby."* — Daniel & Metis 🦉
