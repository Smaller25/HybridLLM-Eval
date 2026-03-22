# Benchmarks Guide

Comprehensive guide to running benchmarks with HybridLLM-Eval.

## Quick Start

```bash
# All default models, all tasks
bash benchmarks/run_lm_eval.sh

# Specific models
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-hybrid-7b

# Specific tasks
bash benchmarks/run_lm_eval.sh --tasks hellaswag,arc

# Long-context (RULER)
bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-4b
```

---

## Task Categories

### Standard Benchmarks (Fast)

**Command**: `bash benchmarks/run_lm_eval.sh standard`

| Task | Description | Metric | Avg Runtime (4B model) |
|------|-------------|--------|------------------------|
| **hellaswag** | Commonsense reasoning | acc_norm | ~10 min |
| **ai2_arc** | Science questions | acc_norm | ~5 min |
| **gsm8k** | Math word problems | exact_match | ~15 min |
| **winogrande** | Pronoun resolution | acc | ~5 min |
| **truthfulqa_mc2** | Truthfulness | acc | ~10 min |

**Total Runtime**: ~45 minutes per model

---

### Recall-Intensive Benchmarks (Slow)

**Command**: `bash benchmarks/run_lm_eval.sh recall`

| Task | Description | Metric | Context Length | Runtime |
|------|-------------|--------|----------------|---------|
| **drop** | Reading comprehension (discrete) | f1 | ~1-2K | ~20 min |
| **longbench_narrativeqa** | Book-level QA | f1 | ~18K | ~45 min |
| **longbench_qasper** | Scientific paper QA | f1 | ~10-20K | ~30 min |

**Requirements**:
- `batch_size=1` (enforced automatically)
- Install LongBench dependencies:
  ```bash
  pip install jieba fuzzywuzzy rouge
  ```

**Total Runtime**: ~1.5 hours per model

---

### Long-Context (RULER)

**Command**: `bash benchmarks/run_lm_eval_ruler.sh`

**Tests**: Retrieval across varying context lengths (4K, 8K, 16K, 32K, 64K, 128K)

**VRAM Requirements** (approximate):
- 4K: ~15-20 GB
- 8K: ~20-30 GB
- 16K: ~30-40 GB
- 32K: ~40-50 GB
- 64K: ~60-70 GB (A100 80GB)
- 128K: ~80 GB (A100 80GB or H100)

**Model Limits**:
- Qwen3.5-4B: Up to 32K
- Nemotron-H-4B: Up to 128K
- OLMo models: Up to 8K

**Runtime**: ~2-4 hours per model (depends on max context length)

---

## Usage Examples

### Run All Tasks (Standard + Recall)

```bash
bash benchmarks/run_lm_eval.sh
```

Default models: qwen3.5-4b, olmo-hybrid-7b, olmo-3-7b

### Run Specific Models

```bash
# Single model
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b

# Multiple models
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-hybrid-7b llama-3.2-3b
```

### Run Specific Tasks

```bash
# Single task
bash benchmarks/run_lm_eval.sh --tasks hellaswag

# Multiple tasks
bash benchmarks/run_lm_eval.sh --tasks hellaswag,arc,gsm8k

# Custom combination
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-3-7b --tasks hellaswag,arc
```

### Run Only Standard (Fast) Tasks

```bash
bash benchmarks/run_lm_eval.sh standard
```

### Run Only Recall-Intensive Tasks

```bash
bash benchmarks/run_lm_eval.sh recall
```

### Run RULER (Long-Context)

```bash
# Default models
bash benchmarks/run_lm_eval_ruler.sh

# Specific model
bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-4b

# Skip confirmation prompt
bash benchmarks/run_lm_eval_ruler.sh --yes
```

---

## Interpreting Results

### Output Location

Results are saved to `results/lm_eval/`:
```
results/lm_eval/
├── qwen3.5-4b.json          # Standard + Recall results
├── olmo-hybrid-7b.json
├── olmo-3-7b.json
├── qwen3.5-4b_ruler.json    # RULER results
└── summary.csv              # CSV summary for easy comparison
```

### JSON Structure

```json
{
  "results": {
    "hellaswag": {
      "acc": 0.5234,
      "acc_norm": 0.6543,
      "acc_stderr": 0.0012
    },
    "gsm8k": {
      "exact_match": 0.3456,
      "exact_match_stderr": 0.0023
    }
  },
  "config": {...},
  "versions": {...}
}
```

### Main Metrics by Task

- **hellaswag, ai2_arc, winogrande**: `acc_norm` (normalized accuracy)
- **gsm8k**: `exact_match`
- **truthfulqa_mc2**: `acc`
- **drop, longbench_***: `f1` or `exact_match`
- **ruler**: `acc` (per context length)

### Summary CSV

Automatically generated at `results/lm_eval/summary.csv`:

| Model | hellaswag | ai2_arc | gsm8k | winogrande | truthfulqa_mc2 |
|-------|-----------|---------|-------|------------|----------------|
| qwen3.5-4b | 0.6543 | 0.5234 | 0.3456 | 0.6789 | 0.4321 |
| olmo-hybrid-7b | 0.6321 | 0.5123 | 0.3234 | 0.6543 | 0.4123 |
| olmo-3-7b | 0.6234 | 0.5012 | 0.3123 | 0.6432 | 0.4012 |

---

## Batch Size and Memory

### Automatic Batch Sizing

By default, lm-eval uses `batch_size=auto` to maximize throughput.

### Manual Batch Size Override

For long-context tasks, batch_size is forced to 1:
```bash
# Automatically done for recall tasks
bash benchmarks/run_lm_eval.sh recall  # uses batch_size=1
```

### Why batch_size=1 for Long Contexts?

**Issue**: 32-bit indexing overflow in attention computation

When context length × batch size exceeds ~32K tokens, PyTorch's indexing fails with:
```
RuntimeError: CUDA error: invalid configuration argument
```

**Solution**: Use `batch_size=1` and `max_batch_size=1` in model args:
```bash
lm_eval --model hf \
    --model_args "pretrained=...,max_batch_size=1" \
    --batch_size 1
```

This is automatically handled by the benchmark scripts.

---

## Expected Performance (Reference)

### Qwen3.5-4B

| Task | Score | Notes |
|------|-------|-------|
| HellaSwag | ~0.65 | Commonsense |
| ARC | ~0.52 | Science |
| GSM8K | ~0.35 | Math |
| Winogrande | ~0.68 | Pronoun |
| TruthfulQA | ~0.43 | Truthfulness |

### OLMo-Hybrid-7B vs OLMo-3-7B

**Typical Findings**:
- Standard tasks: Similar performance (±2%)
- Long-context: Hybrid may have slight advantage
- Reasoning: Depends on task complexity

Use these for controlled architecture comparison.

---

## VRAM Requirements by Task

| Task Type | Model Size | VRAM (bf16) | With 8-bit | With 4-bit |
|-----------|-----------|-------------|------------|------------|
| **Standard** | 2B | 8 GB | 4 GB | 2 GB |
| **Standard** | 4B | 12 GB | 6 GB | 3 GB |
| **Standard** | 7B | 18 GB | 9 GB | 5 GB |
| **Recall (16K ctx)** | 4B | 20 GB | 12 GB | 8 GB |
| **Recall (16K ctx)** | 7B | 30 GB | 18 GB | 12 GB |
| **RULER (32K ctx)** | 4B | 40 GB | 25 GB | 15 GB |
| **RULER (128K ctx)** | 4B | 80 GB | 50 GB | 30 GB |

**Recommendation**: Use A100 40GB for standard tasks, A100 80GB for RULER.

---

## Adding Custom Tasks

### Method 1: Use Existing lm-eval Tasks

```bash
# List available tasks
lm_eval --tasks list

# Run custom task
bash benchmarks/run_lm_eval.sh --tasks mmlu,humaneval
```

### Method 2: Add Custom Task to lm-eval

1. Create task YAML in lm-eval format
2. Place in `lm_eval/tasks/`
3. Run with task name

See [lm-evaluation-harness docs](https://github.com/EleutherAI/lm-evaluation-harness) for details.

---

## Troubleshooting

### OOM During Evaluation

**Solutions**:
1. Use smaller model: `qwen3.5-2b` instead of `qwen3.5-4b`
2. Use quantization:
   ```bash
   # Edit run_lm_eval.sh, add to MODEL_ARGS:
   MODEL_ARGS="$MODEL_ARGS,load_in_8bit=True"
   ```
3. Skip long-context tasks:
   ```bash
   bash benchmarks/run_lm_eval.sh standard  # Skip recall tasks
   ```

### Batch Size Errors

**Error**: `RuntimeError: CUDA error: invalid configuration argument`

**Solution**: Ensure `batch_size=1` for long-context tasks (should be automatic).

### Task Not Found

**Error**: `Task 'xyz' not found`

**Check available tasks**:
```bash
lm_eval --tasks list | grep xyz
```

### Slow Evaluation

**Expected runtimes**:
- Standard tasks: ~45 min per model
- Recall tasks: ~1.5 hours per model
- RULER: ~2-4 hours per model

**Speed up**:
- Use smaller model for testing
- Run standard-only mode
- Use GPU with more VRAM (reduces memory swapping)

---

## Parallel Evaluation (Advanced)

To run multiple models in parallel (if you have multiple GPUs):

```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run_lm_eval.sh --models qwen3.5-4b

# Terminal 2
CUDA_VISIBLE_DEVICES=1 bash benchmarks/run_lm_eval.sh --models olmo-hybrid-7b

# Terminal 3
CUDA_VISIBLE_DEVICES=2 bash benchmarks/run_lm_eval.sh --models olmo-3-7b
```

Or use SLURM job arrays on HPC clusters.

---

## Best Practices

1. **Start Small**: Test with `qwen3.5-2b` and single task first
2. **Monitor VRAM**: Use `nvidia-smi -l 1` in separate terminal
3. **Check Logs**: Evaluation saves samples to JSON for debugging
4. **Compare Architectures**: Use OLMo-Hybrid + OLMo-3 pair for controlled comparison
5. **Batch Processing**: Group models by size to avoid frequent memory cleanup

---

## Next Steps

- [Model selection guide](models.md#model-selection-guide)
- [Installation troubleshooting](troubleshooting.md)
- [Example usage](../examples/quick_start.py)
