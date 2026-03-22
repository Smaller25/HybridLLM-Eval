#!/usr/bin/env python3
"""
Pre-download models for offline use.

Usage:
    python scripts/download_models.py --all
    python scripts/download_models.py --models qwen3.5-4b olmo-hybrid-7b
    python scripts/download_models.py --group hybrid_gdn
"""

import argparse
import sys
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, ".")

from hybridllm_eval import MODEL_REGISTRY, get_model_groups, list_models


def download_model(hf_id: str, trust_remote_code: bool):
    """Download a model to the cache."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nDownloading: {hf_id}")
    print(f"  Trust remote code: {trust_remote_code}")

    # Download tokenizer
    print("  Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        hf_id,
        trust_remote_code=trust_remote_code,
    )

    # Download model
    print("  Downloading model...")
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        trust_remote_code=trust_remote_code,
        torch_dtype="auto",
    )

    print(f"✓ {hf_id} downloaded successfully")
    del model  # Free memory


def main():
    parser = argparse.ArgumentParser(description="Pre-download models")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="Download all models"
    )
    group.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        help="Specific models to download"
    )
    group.add_argument(
        "--group",
        choices=["hybrid_gdn", "hybrid_mamba2", "transformer"],
        help="Download all models of a specific architecture type"
    )

    args = parser.parse_args()

    # Determine which models to download
    if args.all:
        models_to_download = list(MODEL_REGISTRY.keys())
    elif args.models:
        models_to_download = args.models
    else:  # args.group
        groups = get_model_groups()
        models_to_download = groups[args.group]

    print("="*60)
    print(f"  Model Download")
    print("="*60)
    print(f"  Models to download: {len(models_to_download)}")
    for model in models_to_download:
        print(f"    - {model}")
    print()

    # Estimate total size
    total_size_gb = 0
    for model in models_to_download:
        cfg = MODEL_REGISTRY[model]
        # Rough estimate: 2 bytes per parameter for bf16
        param_str = cfg["hf_id"].split("/")[-1]
        if "2b" in param_str.lower() or "2B" in param_str:
            total_size_gb += 4
        elif "3b" in param_str.lower() or "3B" in param_str:
            total_size_gb += 6
        elif "4b" in param_str.lower() or "4B" in param_str:
            total_size_gb += 8
        elif "7b" in param_str.lower() or "7B" in param_str:
            total_size_gb += 14
        elif "8b" in param_str.lower() or "8B" in param_str:
            total_size_gb += 16

    print(f"  Estimated download size: ~{total_size_gb} GB")
    print()

    response = input("Continue? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return

    # Download each model
    print()
    print("Starting downloads...")
    print()

    for i, model in enumerate(models_to_download, 1):
        cfg = MODEL_REGISTRY[model]
        print(f"\n[{i}/{len(models_to_download)}] {model}")
        print("-"*60)

        try:
            download_model(cfg["hf_id"], cfg["trust_remote_code"])
        except Exception as e:
            print(f"✗ Failed to download {model}: {e}")
            continue

    print()
    print("="*60)
    print("  Download Complete!")
    print("="*60)
    print(f"  Successfully downloaded {len(models_to_download)} models")
    print()


if __name__ == "__main__":
    main()
