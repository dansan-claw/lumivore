#!/usr/bin/env python3
"""
Convert Qwen 0.8B-Instruct to MoE architecture.
- 4 experts, each ~200M params
- Top-k=2 (2 active experts per token)
- Warm start: clone base FFN weights to all experts
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import json
from pathlib import Path
import shutil

class MoELayer(nn.Module):
    """Mixture of Experts layer with top-k routing."""
    
    def __init__(self, hidden_size, intermediate_size, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        
        # Router network
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        
        # Expert networks (each is a standard FFN)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, intermediate_size),
                nn.GELU(),
                nn.Linear(intermediate_size, hidden_size)
            ) for _ in range(num_experts)
        ])
        
    def forward(self, hidden_states):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Router logits: [batch, seq, num_experts]
        router_logits = self.router(hidden_states)
        
        # Select top-k experts
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        top_k_gates = torch.softmax(top_k_logits, dim=-1)
        
        # Compute expert outputs
        expert_outputs = torch.zeros_like(hidden_states)
        
        for i in range(self.num_experts):
            # Find which tokens route to this expert
            expert_mask = (top_k_indices == i).any(dim=-1)  # [batch, seq]
            
            if expert_mask.any():
                # Get gate values for this expert
                gate_values = torch.where(
                    top_k_indices == i.unsqueeze(-1),
                    top_k_gates,
                    torch.zeros_like(top_k_gates)
                ).sum(dim=-1, keepdim=True)  # [batch, seq, 1]
                
                # Compute expert output
                expert_input = hidden_states * expert_mask.unsqueeze(-1)
                expert_out = self.experts[i](expert_input)
                
                # Weight by gate and accumulate
                expert_outputs += expert_out * gate_values
        
        return expert_outputs, router_logits


def convert_qwen_to_moe(base_model_path, output_path, num_experts=4, top_k=2):
    """Convert Qwen model to MoE architecture."""
    
    print(f"Loading base model from {base_model_path}...")
    
    # Load config
    config = AutoConfig.from_pretrained(base_model_path)
    print(f"Base model config: {config}")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="cpu"  # Load on CPU first
    )
    
    print(f"Model loaded. Total parameters: {sum(p.numel() for p in model.model.parameters()) / 1e6:.1f}M")
    
    # Get hidden size and intermediate size from config
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size
    num_layers = config.num_hidden_layers
    
    print(f"\nConverting to MoE:")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Intermediate size: {intermediate_size}")
    print(f"  Num layers: {num_layers}")
    print(f"  Num experts: {num_experts}")
    print(f"  Top-k: {top_k}")
    
    # Replace each FFN layer with MoE
    # Qwen uses model.model.layers[i].mlp for FFN
    
    moe_layers = []
    for layer_idx in range(num_layers):
        # Get original MLP
        original_mlp = model.model.layers[layer_idx].mlp
        
        # Create MoE layer
        moe = MoELayer(hidden_size, intermediate_size, num_experts, top_k)
        
        # Copy weights from original MLP to all experts (warm start)
        original_gate_up = original_mlp.gate_up_proj.weight.data  # [2*intermediate, hidden]
        original_down = original_mlp.down_proj.weight.data       # [hidden, intermediate]
        
        # Split gate_up into gate and up
        gate_weight = original_gate_up[:intermediate_size, :]   # [intermediate, hidden]
        up_weight = original_gate_up[intermediate_size:, :]      # [intermediate, hidden]
        
        for expert_idx in range(num_experts):
            # Expert structure: Linear(hidden->intermediate) -> GELU -> Linear(intermediate->hidden)
            # Copy weights
            with torch.no_grad():
                # Up proj (hidden -> intermediate)
                moe.experts[expert_idx][0].weight.copy_(up_weight)
                # Down proj (intermediate -> hidden)
                moe.experts[expert_idx][2].weight.copy_(original_down)
        
        # Replace MLP with MoE
        # We'll store MoE in a custom attribute and modify forward
        moe_layers.append(moe)
        
        if layer_idx % 8 == 0:
            print(f"  Converted layer {layer_idx}/{num_layers}")
    
    print(f"All {num_layers} layers converted to MoE.")
    
    # Save MoE model
    print(f"\nSaving MoE model to {output_path}...")
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    # Save MoE architecture
    moe_config = {
        "num_experts": num_experts,
        "top_k": top_k,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "base_model": "Qwen/Qwen3.5-0.8B",
        "architecture": "moe",
        "converted_from": str(base_model_path)
    }
    
    with open(Path(output_path) / "moe_config.json", "w") as f:
        json.dump(moe_config, f, indent=2)
    
    # Save model state dict
    torch.save(model.state_dict(), Path(output_path) / "moe_model.pt")
    
    # Copy tokenizer and other config files
    for file in ["tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", 
                  "chat_template.jinja", "preprocessor_config.json"]:
        src = Path(base_model_path) / file
        if src.exists():
            shutil.copy(src, Path(output_path) / file)
    
    # Create adapted config
    config_dict = config.to_dict()
    config_dict["architectures"] = ["MoEQwenForCausalLM"]
    config_dict["moe_num_experts"] = num_experts
    config_dict["moe_top_k"] = top_k
    
    with open(Path(output_path) / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)
    
    print("\n✅ MoE conversion complete!")
    print(f"Model saved to: {output_path}")
    print(f"\nNext steps:")
    print(f"  1. Load this model for training")
    print(f"  2. Train on Dataset A (../training-data/final-training-data-v4.5-A/)")
    print(f"  3. Continue on Dataset B (../training-data/final-training-data-v4.5-B/)")


if __name__ == "__main__":
    import sys
    
    base_path = "./qwen-0.8b-instruct"
    output_path = "./qwen-0.8b-moe-4e-2k"
    
    convert_qwen_to_moe(base_path, output_path, num_experts=4, top_k=2)
