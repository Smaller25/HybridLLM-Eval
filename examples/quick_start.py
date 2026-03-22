#!/usr/bin/env python3
"""
Quick start example for HybridLLM-Eval.

Demonstrates:
1. Listing available models
2. Loading a model
3. Inspecting architecture
4. Generating text
5. Running a benchmark task
"""

import sys
sys.path.insert(0, "..")

import hybridllm_eval as hle

def main():
    print("="*60)
    print("  HybridLLM-Eval Quick Start")
    print("="*60)
    print()

    # 1. List available models
    print("[1/5] Available models:")
    print()

    groups = hle.get_model_groups()
    for arch_type, models in groups.items():
        print(f"  {arch_type}:")
        for model in models:
            print(f"    - {model}")
    print()

    # 2. Load a model (using smallest model for demo)
    print("[2/5] Loading model: qwen3.5-2b")
    print()

    model, tokenizer = hle.load_model("qwen3.5-2b", device_map="auto")
    print()

    # 3. Inspect architecture
    print("[3/5] Inspecting architecture:")
    print()

    try:
        layer_map = hle.get_layer_type_map("qwen3.5-2b", model=None)
        print("  (Loaded from cache)")
    except ValueError:
        print("  Computing layer map...")
        layer_map = hle.get_layer_type_map("qwen3.5-2b", model=model)

    total = layer_map['layer_count']
    attention = len(layer_map['attention_indices'])
    linear = len(layer_map['linear_indices'])

    print(f"  Total layers: {total}")
    print(f"  Attention: {attention} ({attention/total*100:.1f}%)")
    print(f"  Linear (SSM): {linear} ({linear/total*100:.1f}%)")
    print()

    # 4. Generate text
    print("[4/5] Testing generation:")
    print()

    prompt = "The capital of France is"
    print(f"  Prompt: {prompt}")

    response = hle.generate_answer(
        model,
        tokenizer,
        prompt,
        max_new_tokens=20,
    )

    print(f"  Generated: {response}")
    print()

    # 5. Example: How to run benchmarks (not executed in demo)
    print("[5/5] Running benchmarks:")
    print()
    print("  To run standard benchmarks:")
    print("    bash benchmarks/run_lm_eval.sh --models qwen3.5-2b")
    print()
    print("  To run specific tasks:")
    print("    bash benchmarks/run_lm_eval.sh --models qwen3.5-2b --tasks hellaswag,arc")
    print()
    print("  To run RULER (long-context):")
    print("    bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-2b")
    print()

    # Complete
    print("="*60)
    print("  Quick Start Complete!")
    print("="*60)
    print()
    print("Next steps:")
    print("  - See docs/models.md for full model list")
    print("  - See docs/benchmarks.md for benchmark details")
    print("  - See scripts/ for more utilities")
    print()


if __name__ == "__main__":
    main()
