#!/bin/bash
# ============================================================
# LM Evaluation Harness - Standard + Recall-intensive Benchmarks
#
# Usage:
#   bash benchmarks/run_lm_eval.sh              # All models, all tasks
#   bash benchmarks/run_lm_eval.sh standard     # Standard tasks only (faster)
#   bash benchmarks/run_lm_eval.sh recall       # Recall-intensive tasks only
#   bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-hybrid-7b
#   bash benchmarks/run_lm_eval.sh --tasks hellaswag,ai2_arc
# ============================================================

set -e

# Default values
MODE="all"
CUSTOM_MODELS=""
CUSTOM_TASKS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --models)
            shift
            CUSTOM_MODELS="$@"
            break
            ;;
        --tasks)
            shift
            CUSTOM_TASKS="$1"
            shift
            ;;
        standard|recall|all)
            MODE="$1"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [standard|recall|all] [--models MODEL1 MODEL2 ...] [--tasks TASKS]"
            exit 1
            ;;
    esac
done

echo "==========================================="
echo "  LM Evaluation Harness"
echo "==========================================="
echo "Mode: $MODE"
echo ""

# Results directory
mkdir -p results/lm_eval

# Tasks to evaluate
TASKS_STANDARD="hellaswag,ai2_arc,gsm8k,winogrande,truthfulqa_mc2"
TASKS_RECALL="drop,longbench_narrativeqa,longbench_qasper"

# Select tasks
if [ -n "$CUSTOM_TASKS" ]; then
    TASKS="$CUSTOM_TASKS"
    echo "Tasks: Custom ($TASKS)"
else
    case $MODE in
        "standard")
            TASKS=$TASKS_STANDARD
            echo "Tasks: Standard benchmarks only"
            ;;
        "recall")
            TASKS=$TASKS_RECALL
            echo "Tasks: Recall-intensive benchmarks only"
            ;;
        "all"|*)
            TASKS="$TASKS_STANDARD,$TASKS_RECALL"
            echo "Tasks: Standard + Recall-intensive"
            ;;
    esac
fi

echo "Benchmarks: $TASKS"
echo ""

# Models to evaluate (hf_id:short_name:trust_remote_code)
if [ -n "$CUSTOM_MODELS" ]; then
    # Convert custom model names to full configs
    MODELS=()
    for model in $CUSTOM_MODELS; do
        case $model in
            qwen3.5-4b-base)
                MODELS+=("Qwen/Qwen3.5-4B-Base:qwen3.5-4b-base:false")
                ;;
            qwen3.5-4b)
                MODELS+=("Qwen/Qwen3.5-4B:qwen3.5-4b:false")
                ;;
            qwen3.5-2b)
                MODELS+=("Qwen/Qwen3.5-2B:qwen3.5-2b:false")
                ;;
            nemotron-h-4b-base)
                MODELS+=("nvidia/Nemotron-H-4B-Base-8K:nemotron-h-4b-base:true")
                ;;
            nemotron-h-4b)
                MODELS+=("nvidia/Nemotron-H-4B-Instruct-128K:nemotron-h-4b:true")
                ;;
            olmo-hybrid-7b)
                MODELS+=("allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true")
                ;;
            olmo-hybrid-think-sft-7b)
                MODELS+=("allenai/OLMo-Hybrid-Think-SFT-7B:olmo-hybrid-think-sft-7b:true")
                ;;
            olmo-3-7b)
                MODELS+=("allenai/Olmo-3-1025-7B:olmo-3-7b:false")
                ;;
            olmo-3-7b-instruct)
                MODELS+=("allenai/Olmo-3-1025-7B-Instruct:olmo-3-7b-instruct:false")
                ;;
            olmo-3-7b-think)
                MODELS+=("allenai/OLMo-3-7B-Think:olmo-3-7b-think:false")
                ;;
            llama-3.2-3b)
                MODELS+=("meta-llama/Llama-3.2-3B:llama-3.2-3b:false")
                ;;
            gemma-3-4b)
                MODELS+=("google/gemma-3-4b-it:gemma-3-4b:false")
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
        "Qwen/Qwen3.5-4B:qwen3.5-4b:false"
        "allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true"
        "allenai/Olmo-3-1025-7B:olmo-3-7b:false"
    )
fi

echo "Models: ${#MODELS[@]} total"
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r hf_id name _ <<< "$model_info"
    echo "  - $name"
done
echo ""

# Evaluate each model
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r hf_id name trust_code <<< "$model_info"

    echo ""
    echo "==========================================="
    echo "  Evaluating: $name"
    echo "==========================================="
    echo "Model: $hf_id"
    echo "Trust remote code: $trust_code"
    echo ""

    # Build model args
    MODEL_ARGS="pretrained=$hf_id,dtype=bfloat16"
    if [ "$trust_code" = "true" ]; then
        MODEL_ARGS="$MODEL_ARGS,trust_remote_code=True"
    fi

    # Determine batch size based on mode
    # Long-context tasks need batch_size=1 to avoid 32-bit indexing issues
    if [ "$MODE" = "recall" ] || [[ "$TASKS" == *"longbench"* ]]; then
        BATCH_SIZE=1
        # Force max_batch_size in model_args to prevent auto-detection
        MODEL_ARGS="$MODEL_ARGS,max_batch_size=1"
    else
        BATCH_SIZE="auto"
    fi

    # Run evaluation
    lm_eval --model hf \
        --model_args "$MODEL_ARGS" \
        --tasks $TASKS \
        --batch_size $BATCH_SIZE \
        --output_path "results/lm_eval/${name}.json" \
        --log_samples

    if [ $? -eq 0 ]; then
        echo "✓ $name evaluation completed"
    else
        echo "✗ $name evaluation failed"
    fi

    # Memory cleanup
    echo "Waiting 30s for memory cleanup..."
    sleep 30
done

echo ""
echo "==========================================="
echo "  All Evaluations Complete!"
echo "==========================================="
echo "Results: results/lm_eval/*.json"
echo ""

# Generate summary
echo "Generating summary..."
python << 'EOF'
import json
import os
from pathlib import Path
import csv

results_dir = Path("results/lm_eval")
if not results_dir.exists():
    print("No results found")
    exit(0)

result_files = list(results_dir.glob("*_ruler.json")) + list(results_dir.glob("*.json"))
result_files = [f for f in result_files if not f.name.endswith("_ruler.json")]

print("\n" + "="*60)
print("  LM Eval Summary")
print("="*60)

# Collect all results
all_results = {}
for result_file in result_files:
    model_name = result_file.stem
    with open(result_file) as f:
        data = json.load(f)
    all_results[model_name] = data.get("results", {})

def main_metric(metrics):
    # lm-eval >= 0.4 keys metrics as "<metric>,<filter>", e.g. "acc,none"
    for name in ("acc", "acc_norm", "exact_match"):
        for key, value in metrics.items():
            if key.split(",")[0] == name and isinstance(value, (int, float)):
                return value
    return None

# Print per-model summary
for model_name, results in sorted(all_results.items()):
    print(f"\n{model_name.upper()}:")
    for task, metrics in sorted(results.items()):
        if isinstance(metrics, dict):
            # Get main metric
            score = main_metric(metrics)
            if score is not None:
                print(f"  {task:20s}: {score:.4f}")

# Export to CSV for easy comparison
csv_path = results_dir / "summary.csv"
if all_results:
    # Collect all tasks
    all_tasks = set()
    for results in all_results.values():
        all_tasks.update(results.keys())
    all_tasks = sorted(all_tasks)

    # Write CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Model'] + all_tasks)
        for model_name in sorted(all_results.keys()):
            row = [model_name]
            for task in all_tasks:
                metrics = all_results[model_name].get(task, {})
                if isinstance(metrics, dict):
                    score = main_metric(metrics)
                    row.append(f"{score:.4f}" if score is not None else "N/A")
                else:
                    row.append("N/A")
            writer.writerow(row)

    print(f"\n✓ Summary exported to {csv_path}")
EOF
