#!/usr/bin/env python3
"""
Interactive chat with the MoE model.
Usage: python3 chat.py --model-path /workspace/qwen-moe-8x
"""

import argparse
import sys
import torch
from utils import load_moe_model


def main():
    parser = argparse.ArgumentParser(description="Chat with MoE model")
    parser.add_argument("--model-path", default="/workspace/qwen-moe-8x", help="Path to MoE model")
    parser.add_argument("--max-tokens", type=int, default=200, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--device", default="cuda:0", help="Device to use")
    args = parser.parse_args()

    print("=" * 60)
    print("  🦉 MoE Model Interactive Chat")
    print("=" * 60)
    print(f"Loading model from: {args.model_path}")
    print(f"Device: {args.device}")
    print()

    model, tokenizer, config = load_moe_model(
        args.model_path,
        device=args.device,
        dtype=torch.bfloat16
    )

    # Get model on GPU properly
    model = model.to(args.device)
    model.eval()

    print("\nModel loaded! Type your prompts below.")
    print("Commands: /quit, /exit, /clear")
    print("-" * 60)

    conversation = []
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["/quit", "/exit", "quit", "exit"]:
            print("Goodbye!")
            break

        if user_input.lower() == "/clear":
            conversation = []
            print("Conversation cleared.")
            continue

        # Build prompt with conversation history
        conversation.append(f"User: {user_input}")
        prompt = "\n".join(conversation) + "\nAssistant:"

        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(args.device)

        # Generate
        print("\nMoE: ", end="", flush=True)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print(response)

        conversation.append(f"Assistant: {response}")


if __name__ == "__main__":
    main()
