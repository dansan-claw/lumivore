#!/usr/bin/env python3
"""
Quick non-interactive test of the trained MoE model.
Usage: python3 test_model.py --model-path ./checkpoints/stage1/final
"""

import argparse
import torch
from utils import load_moe_model


def test_prompt(model, tokenizer, prompt, max_tokens=150, device="cuda:0"):
    """Test a single prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    new_tokens = outputs[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response


def main():
    parser = argparse.ArgumentParser(description="Test MoE model")
    parser.add_argument("--model-path", default="./checkpoints/stage1/final")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print("=" * 60)
    print("  🦉 MoE Model Test - Stage 1")
    print("=" * 60)
    print(f"Loading: {args.model_path}")
    
    model, tokenizer, _ = load_moe_model(
        args.model_path,
        device=args.device,
        dtype=torch.bfloat16
    )
    model = model.to(args.device)
    model.eval()
    
    print("✓ Model loaded\n")
    
    # Test prompts
    tests = [
        ("🐍 Python help", "Write a Python function to add two numbers."),
        ("📋 Task format", "You are an AI assistant. Help the user with their task."),
        ("🔧 Debug", "Fix this: def divide(a,b): return a/b"),
        ("💬 Conversation", "Hello! Can you help me?"),
    ]
    
    for name, prompt in tests:
        print(f"\n{'─' * 60}")
        print(f"  {name}")
        print(f"{'─' * 60}")
        print(f"Prompt: {prompt}")
        print(f"Response:")
        response = test_prompt(model, tokenizer, prompt, max_tokens=120, device=args.device)
        print(f"  {response}")
    
    print(f"\n{'=' * 60}")
    print("  Test complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
