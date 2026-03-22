#!/usr/bin/env python3
"""
Layer architecture inspection tool.

Usage:
    python scripts/inspect_layers.py --model qwen3.5-4b
    python scripts/inspect_layers.py --model olmo-hybrid-7b --output layer_map.json
    python scripts/inspect_layers.py --model nemotron-h-4b --device-map cpu
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, ".")

from hybridllm_eval import (
    MODEL_REGISTRY,
    load_model,
    get_layer_type_map,
    print_layer_summary,
)


def main():
    parser = argparse.ArgumentParser(description="Inspect model layer architecture")
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to inspect"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save layer map to JSON file"
    )
    parser.add_argument(
        "--device-map",
        default="cpu",
        help="Device map (use 'cpu' for quick inspection)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recompute even if cached"
    )

    args = parser.parse_args()

    print("="*60)
    print(f"  Layer Inspection: {args.model}")
    print("="*60)
    print()

    # Try to load from cache first
    layer_map = None
    if not args.force:
        try:
            layer_map = get_layer_type_map(args.model, model=None)
            print("✓ Loaded layer map from cache")
            print()
        except ValueError:
            pass

    # Load model and compute if needed
    if layer_map is None:
        print("Loading model...")
        print(f"  (Using device_map='{args.device_map}' for inspection)")
        print()

        model, _ = load_model(
            args.model,
            device_map=args.device_map,
            verbose=False,
        )

        print("Computing layer map...")
        layer_map = get_layer_type_map(args.model, model=model)
        print()

    # Print summary
    print_layer_summary(layer_map, model_name=args.model)
    print()

    # Save to file if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(layer_map, f, indent=2)
        print(f"✓ Layer map saved to {output_path}")
        print()

    # Print architecture statistics
    total_layers = layer_map['layer_count']
    attention_count = len(layer_map['attention_indices'])
    linear_count = len(layer_map['linear_indices'])

    print("Architecture Statistics:")
    print(f"  Total layers: {total_layers}")
    print(f"  Attention layers: {attention_count} ({attention_count/total_layers*100:.1f}%)")
    print(f"  Linear (SSM) layers: {linear_count} ({linear_count/total_layers*100:.1f}%)")

    if attention_count > 0 and linear_count > 0:
        ratio = linear_count / attention_count
        print(f"  SSM:Attention ratio: {ratio:.2f}:1")
    print()


if __name__ == "__main__":
    main()
