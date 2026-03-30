#!/bin/bash
# ============================================================
# LM Evaluation - RULER (Long-context Retrieval)
#
# Tests: 4K, 8K, 16K, 32K, 64K, 128K contexts
#
# Usage:
#   bash benchmarks/run_lm_eval_ruler.sh
#   bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-4b
#   bash benchmarks/run_lm_eval_ruler.sh --context-lengths 4k,8k,16k
# ============================================================

set -e

# Default values
CUSTOM_MODELS=""
CUSTOM_CTX_LENGTHS=""
SKIP_CONFIRM=false
OUTPUT_DIR="results/lm_eval"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --models)
            shift
            CUSTOM_MODELS="$@"
            break
            ;;
        --context-lengths)
            shift
            CUSTOM_CTX_LENGTHS="$1"
            shift
            ;;
        --output-dir)
            shift
            OUTPUT_DIR="$1"
            shift
            ;;
        --yes|-y)
            SKIP_CONFIRM=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--models MODEL1 MODEL2 ...] [--context-lengths 4k,8k,...] [--output-dir DIR] [--yes]"
            exit 1
            ;;
    esac
done

echo "==========================================="
echo "  RULER - Long-Context Retrieval"
echo "==========================================="
echo ""

# VRAM warnings
echo "⚠️  VRAM Requirements (approximate):"
echo "   - 4K:  ~15-20 GB"
echo "   - 8K:  ~20-30 GB"
echo "   - 16K: ~30-40 GB"
echo "   - 32K: ~40-50 GB"
echo "   - 64K: ~60-70 GB"
echo "   - 128K: ~80 GB (A100 80GB required)"
echo ""

if [ "$SKIP_CONFIRM" = false ]; then
    read -p "Continue? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Results directory
mkdir -p "$OUTPUT_DIR"

# Models to evaluate
if [ -n "$CUSTOM_MODELS" ]; then
    MODELS=()
    for model in $CUSTOM_MODELS; do
        case $model in
            qwen3.5-4b-base)
                MODELS+=("Qwen/Qwen3.5-4B-Base:qwen3.5-4b-base:false:32k")
                ;;
            qwen3.5-4b)
                MODELS+=("Qwen/Qwen3.5-4B:qwen3.5-4b:false:32k")
                ;;
            qwen3.5-2b)
                MODELS+=("Qwen/Qwen3.5-2B:qwen3.5-2b:false:32k")
                ;;
            nemotron-h-4b-base)
                MODELS+=("nvidia/Nemotron-H-4B-Base-8K:nemotron-h-4b-base:true:8k")
                ;;
            nemotron-h-4b)
                MODELS+=("nvidia/Nemotron-H-4B-Instruct-128K:nemotron-h-4b:true:128k")
                ;;
            olmo-hybrid-7b)
                MODELS+=("allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true:8k")
                ;;
            olmo-hybrid-instruct-sft-7b)
                MODELS+=("allenai/Olmo-Hybrid-Instruct-SFT-7B:olmo-hybrid-instruct-sft-7b:true:32k")
                ;;
            olmo-3-7b)
                MODELS+=("allenai/Olmo-3-1025-7B:olmo-3-7b:false:8k")
                ;;
            olmo-3-7b-instruct)
                MODELS+=("allenai/Olmo-3-7B-Instruct:olmo-3-7b-instruct:true:8k")
                ;;
            olmo-3-7b-instruct-sft)
                MODELS+=("allenai/Olmo-3-7B-Instruct-SFT:olmo-3-7b-instruct-sft:true:8k")
                ;;
            *)
                echo "Unknown model: $model"
                exit 1
                ;;
        esac
    done
else
    # Default model set
    MODELS=(
        "Qwen/Qwen3.5-4B:qwen3.5-4b:false:32k"
        "allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true:8k"
        "allenai/Olmo-3-1025-7B:olmo-3-7b:false:8k"
    )
fi

echo "Models: ${#MODELS[@]} total"
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r hf_id name _ max_ctx <<< "$model_info"
    echo "  - $name (max context: $max_ctx)"
done
echo ""

# Evaluate each model
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r hf_id name trust_code max_ctx <<< "$model_info"

    echo ""
    echo "==========================================="
    echo "  RULER: $name"
    echo "==========================================="
    echo "Model: $hf_id"
    echo "Max context: $max_ctx"
    echo ""

    # Build model args
    # Force max_batch_size=1 to prevent auto-detection in generate_until
    # (RULER uses very long contexts that can exceed 32-bit indexing)
    MODEL_ARGS="pretrained=$hf_id,dtype=bfloat16,max_batch_size=1"
    if [ "$trust_code" = "true" ]; then
        MODEL_ARGS="$MODEL_ARGS,trust_remote_code=True"
    fi

    # Estimate VRAM and warn if insufficient
    echo "⚠️  This will use significant VRAM. Monitor GPU memory usage."
    echo ""

    # Run RULER evaluation
    lm_eval --model hf \
        --model_args "$MODEL_ARGS" \

        --tasks ruler \
        --batch_size 1 \
        --output_path "${OUTPUT_DIR}/${name}_ruler.json" \
        --log_samples

    if [ $? -eq 0 ]; then
        echo "✓ $name RULER completed"
    else
        echo "✗ $name RULER failed (likely OOM)"
        echo "  Try with a smaller model or reduce context lengths"
        echo "  Continuing with next model..."
    fi

    # Memory cleanup
    echo "Waiting 30s for memory cleanup..."
    sleep 30
done

echo ""
echo "==========================================="
echo "  RULER Evaluation Complete!"
echo "==========================================="
echo "Results: ${OUTPUT_DIR}/*_ruler.json"
echo ""

# Summary
python << 'EOF'
import json
from pathlib import Path

results_dir = Path("results/lm_eval")

# lm_eval v0.4+ writes to directory structure:
#   results/lm_eval/{name}_ruler.json/{model_hash}/results_{timestamp}.json
ruler_entries = []
for model_dir in sorted(results_dir.iterdir()):
    if model_dir.is_dir() and model_dir.name.endswith("_ruler.json"):
        candidates = list(model_dir.glob("*/results_*.json"))
        if candidates:
            newest = max(candidates, key=lambda p: p.stat().st_mtime)
            ruler_entries.append((model_dir.name.removesuffix("_ruler.json"), newest))

# Fallback: flat files from older lm_eval versions
for f in results_dir.glob("*_ruler.json"):
    if f.is_file():
        name = f.stem.replace("_ruler", "")
        if name not in [e[0] for e in ruler_entries]:
            ruler_entries.append((name, f))

if not ruler_entries:
    print("No RULER results found")
    exit(0)

print("\n" + "="*60)
print("  RULER Summary (Long-Context Retrieval)")
print("="*60)

for model_name, result_file in ruler_entries:
    with open(result_file) as f:
        data = json.load(f)

    print(f"\n{model_name.upper()}:")
    results = data.get("results", {})

    # RULER typically has subtasks by context length
    ruler_tasks = {k: v for k, v in results.items() if 'ruler' in k.lower()}

    if ruler_tasks:
        for task, metrics in sorted(ruler_tasks.items()):
            if isinstance(metrics, dict) and 'acc' in metrics:
                # Extract context length from task name
                ctx_len = "unknown"
                for length in ["4k", "8k", "16k", "32k", "64k", "128k"]:
                    if length in task.lower():
                        ctx_len = length.upper()
                        break

                print(f"  {ctx_len:8s}: {metrics['acc']:.4f}")
    else:
        # Overall RULER score
        if 'ruler' in results and isinstance(results['ruler'], dict):
            acc = results['ruler'].get('acc', 'N/A')
            print(f"  Overall: {acc}")
        else:
            print("  No RULER results found")

print("\n" + "="*60)
EOF
