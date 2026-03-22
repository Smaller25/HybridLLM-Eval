#!/usr/bin/env python3
"""
Quick model loading and generation test.

Usage:
    python scripts/test_model.py --model qwen3.5-4b
    python scripts/test_model.py --model olmo-hybrid-7b --prompt "What is the capital of France?"
    python scripts/test_model.py --model nemotron-h-4b --device-map cpu
"""

import argparse
import sys
import torch

# Add parent directory to path
sys.path.insert(0, ".")

from hybridllm_eval import (
    MODEL_REGISTRY,
    load_model,
    get_model_device,
    generate_answer,
    get_layer_type_map,
    print_layer_summary,
)


def main():
    parser = argparse.ArgumentParser(description="Test model loading and generation")
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to test"
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Test prompt"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Device map (auto, cpu, cuda:0, etc.)"
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Use 8-bit quantization"
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Use 4-bit quantization"
    )
    parser.add_argument(
        "--inspect-layers",
        action="store_true",
        help="Inspect layer architecture"
    )

    args = parser.parse_args()

    print("="*60)
    print(f"  Testing Model: {args.model}")
    print("="*60)
    print()

    # Load model
    print("[1/3] Loading model...")
    model, tokenizer = load_model(
        args.model,
        device_map=args.device_map,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
    )
    print()

    # Test generation
    print("[2/3] Testing generation...")
    print(f"Prompt: {args.prompt}")
    print()

    response = generate_answer(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    print("Generated:")
    print(f"  {response}")
    print()

    # Inspect layers if requested
    if args.inspect_layers:
        print("[3/3] Inspecting layer architecture...")
        try:
            # Try to load from cache first, else compute
            layer_map = get_layer_type_map(args.model, model=None)
            print("  (Loaded from cache)")
        except ValueError:
            print("  Computing layer map (this may take a moment)...")
            layer_map = get_layer_type_map(args.model, model=model)

        print_layer_summary(layer_map, model_name=args.model)
    else:
        print("[3/3] Skipping layer inspection (use --inspect-layers to enable)")
        print()

    # Print summary
    print("="*60)
    print("  Test Complete!")
    print("="*60)
    print(f"  Model: {args.model}")
    print(f"  Device: {get_model_device(model)}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM allocated: {allocated:.2f} GB")

    print()


if __name__ == "__main__":
    main()
