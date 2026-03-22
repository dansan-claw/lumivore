# Training Code

This directory contains the complete training pipeline for Lumivore-1.2B.

## Scripts

| Script | Purpose |
|--------|---------|
| `convert_to_moe_v2.py` | Convert Qwen2.5-0.5B to 8-expert MoE |
| `train_stage1.py` | Full fine-tuning on Dataset A |
| `train_stage2.py` | LoRA fine-tuning on Dataset B |
| `evaluate.py` | Evaluation and expert analysis |
| `utils.py` | Shared utilities |
| `chat.py` | Interactive inference |
| `test_model.py` | Quick model tests |
| `monitor.py` | Terminal training monitor |
| `dashboard_server.py` | Web-based training dashboard |

## Documentation

| File | Description |
|------|-------------|
| `README-practical.md` | Complete practical training plan |
| `README-v2.md` | Original aspirational plan (reference) |
| `STATUS.md` | Pre-training test results |
| `VALIDATION_LOG.md` | Script validation results |
| `CHANGES.md` | Modification history |
| `DASHBOARD.md` | Dashboard documentation |

## Usage

See [../README.md](../README.md) for quick start instructions.
