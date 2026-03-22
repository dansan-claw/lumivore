# LumiVore-1.2B Model Card

## Model Description

LumiVore-1.2B is a Mixture-of-Experts (MoE) language model fine-tuned for agentic workflows and conversational AI, trained entirely on consumer hardware.

- **Developed by**: Daniel van Eek / LumiVore AI
- **Model type**: Causal language model (MoE)
- **Language**: English
- **License**: Apache 2.0
- **Finetuned from**: Qwen/Qwen2.5-0.5B-Instruct

## Model Sources

- **Repository**: https://github.com/dansan-claw/lumivore
- **HuggingFace**: https://huggingface.co/LumiVore/lumivore-1.2b
- **Demo**: https://lumivore.ai

## Uses

### Intended Use
- OpenClaw agent behavior modeling
- Tool use and API call generation
- Multi-turn conversation with context
- Session management and memory
- Terminal command assistance

### Out-of-Scope Use
- Not suitable for general knowledge QA
- Not a replacement for frontier models (GPT-4, Claude, etc.)
- Not evaluated for safety-critical applications
- Limited long-context capability (2048 tokens trained)

## How to Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "LumiVore/lumivore-1.2b",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("LumiVore/lumivore-1.2b")

prompt = "You are a helpful AI assistant.\n\nUser: Hello!\nAssistant:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.7,
    do_sample=True
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Training Data

| Dataset | Size | Description |
|---------|------|-------------|
| Stage 1 | ~11.6K | General agentic capabilities |
| Stage 2 | ~11.9K | OpenClaw specialization |
| **Total** | ~23.6K | Mixed instruction-following |

See [Training Datasets](./datasets/) for details.

## Training Procedure

### Hardware
- AMD RX 7600 XT (16GB VRAM)
- Single GPU, no distributed training

### Training Time
- Stage 1: ~5.4 hours
- Stage 2: ~5 hours
- **Total**: ~10 hours

### Techniques
- 8-bit AdamW optimizer
- Gradient checkpointing
- bfloat16 mixed precision
- LoRA (rank=64) for Stage 2

## Evaluation

The model is evaluated on:
- Tool call accuracy
- Session coherence
- Format compliance
- Comparison vs base Qwen2.5-0.5B

See [Evaluation Results](../training/evaluation/) for detailed metrics.

## Limitations

- **Size**: 1.36B total params is small by modern standards
- **Training data**: 23K examples vs millions for production models
- **Identity**: May occasionally claim to be other models
- **Knowledge**: Limited to training data; no real-time information
- **Safety**: No RLHF or safety fine-tuning

## Bias, Risks, and Limitations

This model has not been evaluated for harmful outputs, biases, or safety. Use at your own risk.

## Citation

```bibtex
@misc{lumivore-1.2b,
  title={LumiVore-1.2B: A Mixture-of-Experts Model for Agentic AI},
  author={van Eek, Daniel},
  year={2026},
  url={https://huggingface.co/LumiVore/lumivore-1.2b}
}
```

## Contact

- Discord: https://discord.gg/M7U8JCUukD
- Email: hello@lumivore.ai

---

*LumiVore AI explores the future of intelligent systems.*
