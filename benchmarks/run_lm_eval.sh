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
#   bash benchmarks/run_lm_eval.sh --limit 20 --models olmo-hybrid-instruct-sft-7b
# ============================================================

set -e

# Default values
MODE="all"
CUSTOM_MODELS=""
CUSTOM_TASKS=""
LIMIT=""
OUTPUT_DIR="results/lm_eval"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --output-dir)
            shift
            OUTPUT_DIR="$1"
            shift
            ;;
        --models)
            shift
            CUSTOM_MODELS="$@"
            break
            ;;
        --limit)
            shift
            LIMIT="$1"
            shift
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
            echo "Usage: $0 [standard|recall|all] [--limit N] [--models MODEL1 MODEL2 ...] [--tasks TASKS]"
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
mkdir -p "$OUTPUT_DIR"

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

# Models to evaluate (hf_id:short_name:trust_remote_code:chat)
# chat=true for instruct/chat/think models that need apply_chat_template
if [ -n "$CUSTOM_MODELS" ]; then
    # Convert custom model names to full configs
    MODELS=()
    for model in $CUSTOM_MODELS; do
        case $model in
            qwen3.5-4b-base)
                MODELS+=("Qwen/Qwen3.5-4B-Base:qwen3.5-4b-base:false:false")
                ;;
            qwen3.5-4b)
                MODELS+=("Qwen/Qwen3.5-4B:qwen3.5-4b:false:true")
                ;;
            qwen3.5-2b)
                MODELS+=("Qwen/Qwen3.5-2B:qwen3.5-2b:false:true")
                ;;
            nemotron-h-4b-base)
                MODELS+=("nvidia/Nemotron-H-4B-Base-8K:nemotron-h-4b-base:true:false")
                ;;
            nemotron-h-4b)
                MODELS+=("nvidia/Nemotron-H-4B-Instruct-128K:nemotron-h-4b:true:true")
                ;;
            olmo-hybrid-7b)
                MODELS+=("allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true:false")
                ;;
            olmo-hybrid-instruct-sft-7b)
                MODELS+=("allenai/Olmo-Hybrid-Instruct-SFT-7B:olmo-hybrid-instruct-sft-7b:true:true")
                ;;
            olmo-hybrid-think-sft-7b)
                MODELS+=("allenai/OLMo-Hybrid-Think-SFT-7B:olmo-hybrid-think-sft-7b:true:true")
                ;;
            olmo-3-7b)
                MODELS+=("allenai/Olmo-3-1025-7B:olmo-3-7b:false:false:8192")
                ;;
            olmo-3-7b-instruct)
                MODELS+=("allenai/Olmo-3-7B-Instruct:olmo-3-7b-instruct:true:true")
                ;;
            olmo-3-7b-instruct-sft)
                MODELS+=("allenai/Olmo-3-7B-Instruct-SFT:olmo-3-7b-instruct-sft:true:true")
                ;;
            olmo-3-7b-think)
                MODELS+=("allenai/OLMo-3-7B-Think:olmo-3-7b-think:false:true")
                ;;
            llama-3.2-3b)
                MODELS+=("meta-llama/Llama-3.2-3B:llama-3.2-3b:false:false")
                ;;
            gemma-3-4b)
                MODELS+=("google/gemma-3-4b-it:gemma-3-4b:false:true")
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
        "Qwen/Qwen3.5-4B:qwen3.5-4b:false:true"
        "allenai/Olmo-Hybrid-7B:olmo-hybrid-7b:true:false"
        "allenai/Olmo-3-1025-7B:olmo-3-7b:false:false"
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
    IFS=':' read -r hf_id name trust_code chat <<< "$model_info"

    echo ""
    echo "==========================================="
    echo "  Evaluating: $name"
    echo "==========================================="
    echo "Model: $hf_id"
    echo "Trust remote code: $trust_code"
    echo "Chat template: $chat"
    echo ""

    # Build model args
    MODEL_ARGS="pretrained=$hf_id,dtype=bfloat16"
    if [ "$trust_code" = "true" ]; then
        MODEL_ARGS="$MODEL_ARGS,trust_remote_code=True"
    fi


    # Build chat template flags
    CHAT_FLAGS=""
    if [ "$chat" = "true" ]; then
        CHAT_FLAGS="--apply_chat_template --fewshot_as_multiturn"
    fi

    # Determine batch size based on mode
    # Long-context tasks need batch_size=1 to avoid 32-bit indexing issues
    if [ "$MODE" = "recall" ] || [[ "$TASKS" == *"longbench"* ]] || [[ "$TASKS" == *"ruler"* ]]; then
        BATCH_SIZE=1
        # Force max_batch_size in model_args to prevent auto-detection
        MODEL_ARGS="$MODEL_ARGS,max_batch_size=1"
    else
        BATCH_SIZE="auto"
    fi

    # Build limit flag
    LIMIT_FLAG=""
    if [ -n "$LIMIT" ]; then
        LIMIT_FLAG="--limit $LIMIT"
    fi

    # Split tasks into three groups:
    # - Standard: short tasks, use chat template
    # - LongBench: already-formatted prompts, chat template causes duplication
    # - RULER: synthetic prompts, chat template is fine and needed for instruct models
    STANDARD_TASKS=""
    LONGBENCH_TASKS=""
    RULER_TASKS=""
    IFS=',' read -ra TASK_LIST <<< "$TASKS"
    for task in "${TASK_LIST[@]}"; do
        if [[ "$task" == *"longbench"* ]] || [[ "$task" == "drop" ]]; then
            LONGBENCH_TASKS="${LONGBENCH_TASKS:+$LONGBENCH_TASKS,}$task"
        elif [[ "$task" == *"ruler"* ]]; then
            RULER_TASKS="${RULER_TASKS:+$RULER_TASKS,}$task"
        else
            STANDARD_TASKS="${STANDARD_TASKS:+$STANDARD_TASKS,}$task"
        fi
    done

    EVAL_SUCCESS=true

    # Run standard tasks (with chat template if applicable)
    if [ -n "$STANDARD_TASKS" ]; then
        echo "Running standard tasks: $STANDARD_TASKS"
        lm_eval --model hf \
            --model_args "$MODEL_ARGS" \
            --tasks $STANDARD_TASKS \
            --batch_size $BATCH_SIZE \
            --output_path "${OUTPUT_DIR}/${name}_standard.json" \
            --log_samples \
            $CHAT_FLAGS \
            $LIMIT_FLAG
        [ $? -ne 0 ] && EVAL_SUCCESS=false
    fi

    # Run LongBench tasks (without chat template — avoids instruction duplication)
    if [ -n "$LONGBENCH_TASKS" ]; then
        echo "Running LongBench tasks: $LONGBENCH_TASKS"
        lm_eval --model hf \
            --model_args "$MODEL_ARGS" \
            --tasks $LONGBENCH_TASKS \
            --batch_size 1 \
            --output_path "${OUTPUT_DIR}/${name}_longbench.json" \
            --log_samples \
            $LIMIT_FLAG
        [ $? -ne 0 ] && EVAL_SUCCESS=false
    fi

    # Run RULER tasks (with chat template if applicable)
    if [ -n "$RULER_TASKS" ]; then
        echo "Running RULER tasks: $RULER_TASKS"
        lm_eval --model hf \
            --model_args "$MODEL_ARGS" \
            --tasks $RULER_TASKS \
            --batch_size 1 \
            --output_path "${OUTPUT_DIR}/${name}_ruler.json" \
            --log_samples \
            $CHAT_FLAGS \
            $LIMIT_FLAG
        [ $? -ne 0 ] && EVAL_SUCCESS=false
    fi

    if [ "$EVAL_SUCCESS" = true ]; then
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
echo "Results: ${OUTPUT_DIR}/*.json"
echo ""

# Generate summary
echo "Generating summary..."
python - "$OUTPUT_DIR" << 'PYEOF'
import json
import os
from pathlib import Path
import csv

import sys
results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/lm_eval")
if not results_dir.exists():
    print("No results found")
    exit(0)

# lm_eval v0.4+ writes results to a directory structure:
#   results/lm_eval/{name}.json/{model_hash}/results_{timestamp}.json
# Find the most recent results file within each model output directory.
result_files = []
for model_dir in sorted(results_dir.iterdir()):
    if not model_dir.is_dir() or not model_dir.name.endswith(".json"):
        continue
    suffix = model_dir.name
    if suffix.endswith("_ruler.json"):
        continue
    model_name = suffix.removesuffix("_standard.json").removesuffix("_longbench.json").removesuffix("_ruler.json").removesuffix(".json")
    # Find the newest results_*.json inside the nested subdirectory
    candidates = list(model_dir.glob("*/results_*.json"))
    if candidates:
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        result_files.append((model_name, newest))

# Fallback: also check for flat .json files (older lm_eval versions)
for f in results_dir.glob("*.json"):
    if f.is_file() and not f.name.endswith("_ruler.json"):
        model_name = f.stem.removesuffix("_standard").removesuffix("_longbench").removesuffix("_ruler")
        result_files.append((model_name, f))

print("\n" + "="*60)
print("  LM Eval Summary")
print("="*60)

# Collect all results
all_results = {}
for model_name, result_file in result_files:
    if model_name in all_results:
        continue  # directory-based result takes precedence
    with open(result_file) as f:
        data = json.load(f)
    all_results[model_name] = data.get("results", {})

# Print per-model summary
for model_name, results in sorted(all_results.items()):
    print(f"\n{model_name.upper()}:")
    for task, metrics in sorted(results.items()):
        if isinstance(metrics, dict):
            # Get main metric
            if "acc" in metrics:
                print(f"  {task:20s}: {metrics['acc']:.4f}")
            elif "acc_norm" in metrics:
                print(f"  {task:20s}: {metrics['acc_norm']:.4f}")
            elif "exact_match" in metrics:
                print(f"  {task:20s}: {metrics['exact_match']:.4f}")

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
                    score = metrics.get('acc') or metrics.get('acc_norm') or metrics.get('exact_match')
                    row.append(f"{score:.4f}" if score is not None else "N/A")
                else:
                    row.append("N/A")
            writer.writerow(row)

    print(f"\n✓ Summary exported to {csv_path}")
PYEOF
