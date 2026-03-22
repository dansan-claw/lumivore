# LumiVore Training Datasets

All training datasets are available on HuggingFace Hub under the [LumiVore organization](https://huggingface.co/LumiVore).

## Dataset Overview

### Stage 1: General Agentic Training
**Dataset**: `LumiVore/lumivore-stage1-training-data`  
**Size**: ~11,600 examples  
**Purpose**: Build general agent capabilities

**Composition:**
- TerminalTrajectories: Real terminal command sessions
- OpenThoughts: Multi-step reasoning chains
- **Focus**: Tool use, reasoning, command execution

### Stage 2: OpenClaw Specialization
**Dataset**: `LumiVore/lumivore-stage2-training-data`  
**Size**: ~11,900 examples  
**Purpose**: Specialize for OpenClaw agent behavior

**Composition:**
- OpenClaw session logs (sanitized)
- Agent tool call patterns
- Session management examples
- **Focus**: Heartbeats, skills, memory, multi-turn conversations

### Stage 3: Identity & Conciseness (Experimental)
**Dataset**: `LumiVore/lumivore-stage3-identity-dataset`  
**Size**: 150 examples  
**Purpose**: Address identity confusion and verbosity

**Composition:**
- Identity clarification examples
- Conciseness training
- Conversational flow patterns
- **Note**: This dataset was used for Stage 3 training which showed signs of overfitting. The model in the failed directory used this.

## Total Training Data

**~23,650 examples** across all stages

## Format

All datasets follow the Alpaca format:
```json
{
  "instruction": "...",
  "input": "...",
  "output": "..."
}
```

## Citation

```bibtex
@dataset{lumivore-training-data,
  author = {van Eek, Daniel},
  title = {LumiVore Training Datasets},
  year = {2026},
  publisher = {HuggingFace},
  url = {https://huggingface.co/LumiVore}
}
```
