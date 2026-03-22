# Model Reference

Complete reference for all 14 supported models.

## Quick Reference Table

| Short Name | HuggingFace ID | Arch Type | Params | Context | VRAM | Trust Code |
|------------|----------------|-----------|--------|---------|------|------------|
| **Hybrid Models (GDN 3:1)** |
| qwen3.5-4b-base | Qwen/Qwen3.5-4B-Base | hybrid_gdn | 4B | 32K | 12GB | No |
| qwen3.5-4b | Qwen/Qwen3.5-4B | hybrid_gdn | 4B | 32K | 12GB | No |
| qwen3.5-2b | Qwen/Qwen3.5-2B | hybrid_gdn | 2B | 32K | 8GB | No |
| olmo-hybrid-7b | allenai/Olmo-Hybrid-7B | hybrid_gdn | 7B | 8K | 18GB | Yes |
| olmo-hybrid-think-sft-7b | allenai/OLMo-Hybrid-Think-SFT-7B | hybrid_gdn | 7B | 8K | 18GB | Yes |
| **Hybrid Models (Mamba2)** |
| nemotron-h-4b-base | nvidia/Nemotron-H-4B-Base-8K | hybrid_mamba2 | 4B | 8K | 12GB | Yes |
| nemotron-h-4b | nvidia/Nemotron-H-4B-Instruct-128K | hybrid_mamba2 | 4B | 128K | 16GB | Yes |
| nemotron-h-8b | nvidia/Nemotron-H-8B-Reasoning-128K | hybrid_mamba2 | 8B | 128K | 24GB | Yes |
| **Transformer Baselines** |
| olmo-3-7b | allenai/Olmo-3-1025-7B | transformer | 7B | 8K | 18GB | No |
| olmo-3-7b-instruct | allenai/Olmo-3-1025-7B-Instruct | transformer | 7B | 8K | 18GB | No |
| olmo-3-7b-think | allenai/OLMo-3-7B-Think | transformer | 7B | 8K | 18GB | No |
| llama-3.2-3b | meta-llama/Llama-3.2-3B | transformer | 3B | 8K | 10GB | No |
| gemma-3-4b | google/gemma-3-4b-it | transformer | 4B | 8K | 12GB | No |

---

## Detailed Model Descriptions

### Qwen3.5 (Hybrid GDN)

**Architecture**: 3:1 GDN-to-Attention ratio

#### qwen3.5-4b-base
- **Purpose**: Base model for research (no instruction tuning)
- **Use Case**: Unbiased evaluation, fine-tuning base
- **Notes**: Preferred over instruct version for controlled experiments

#### qwen3.5-4b
- **Purpose**: Instruction-tuned variant
- **Special Features**: Thinking mode (off by default)
  - Enable with: `tokenizer.thinking_mode = True`
  - Outputs `<think>...</think>` blocks (auto-stripped by `generate_answer()`)
- **Use Case**: Chat, instruction-following tasks

#### qwen3.5-2b
- **Purpose**: Smaller variant for limited VRAM
- **Performance**: Lower than 4B but still capable
- **Use Case**: Quick testing, resource-constrained environments

---

### Nemotron-H (Hybrid Mamba2)

**Architecture**: Mamba2-dominant (only 4 attention layers across 40 total layers)

**Critical Requirement**: Triton 3.2.0 (3.1.0 causes kernel errors)

#### nemotron-h-4b-base
- **Purpose**: 8K context base model
- **Use Case**: Standard benchmarks, research base

#### nemotron-h-4b
- **Purpose**: 128K context instruct model
- **Special Features**: Extreme long-context capability
- **Batch Size**: MUST use `batch_size=1` for contexts >16K
- **Use Case**: Long-context benchmarks (RULER), document QA

#### nemotron-h-8b
- **Purpose**: 8B scale reasoning model
- **Special Features**: Optimized for multi-step reasoning
- **Use Case**: Complex reasoning tasks, long-context reasoning

---

### OLMo Hybrid (Hybrid GDN)

**Architecture**: 3:1 GDN-to-Attention ratio

**Key Feature**: Paired with OLMo-3 (same training data) for controlled comparison

#### olmo-hybrid-7b
- **Purpose**: Hybrid architecture baseline
- **Controlled Comparison**: Use with `olmo-3-7b` to isolate architecture effects
- **Use Case**: Architecture comparison studies

#### olmo-hybrid-think-sft-7b
- **Purpose**: Extended reasoning variant
- **Special Features**:
  - Outputs thinking traces with `<think>` tags
  - Use `max_new_tokens=256+` for full reasoning
- **Use Case**: Chain-of-thought, reasoning benchmarks

---

### OLMo-3 (Transformer Baseline)

**Architecture**: Standard Transformer

**Key Feature**: Paired with OLMo-Hybrid (same training data)

#### olmo-3-7b
- **Purpose**: Controlled transformer baseline
- **Controlled Comparison**: Use with `olmo-hybrid-7b` to isolate architecture effects
- **Use Case**: Architecture comparison studies

#### olmo-3-7b-instruct
- **Purpose**: Instruction-tuned variant
- **Hypothesis**: May follow context better than base model
- **Use Case**: Instruction-following, context-adherence studies

#### olmo-3-7b-think
- **Purpose**: Extended reasoning variant
- **Special Features**: Outputs thinking traces (like OLMo-Hybrid-Think)
- **Use Case**: Reasoning benchmarks, ablation studies

---

### Other Transformer Baselines

#### llama-3.2-3b
- **Purpose**: Size-matched transformer baseline (~3B params)
- **Strengths**: Well-established benchmark, strong performance
- **Use Case**: Size-controlled comparisons with Qwen3.5-2B/4B

#### gemma-3-4b
- **Purpose**: Size-matched transformer baseline (~4B params)
- **Strengths**: Google's latest, instruction-tuned
- **Use Case**: Size-controlled comparisons with Qwen3.5-4B

---

## Usage Examples

### Load Model by Short Name

```python
import hybridllm_eval as hle

# Hybrid GDN model
model, tokenizer = hle.load_model("qwen3.5-4b")

# Hybrid Mamba2 model
model, tokenizer = hle.load_model("nemotron-h-4b")

# Transformer baseline
model, tokenizer = hle.load_model("olmo-3-7b")
```

### Model with Quantization

```python
# 8-bit (reduces VRAM ~2x)
model, tokenizer = hle.load_model("olmo-hybrid-7b", load_in_8bit=True)

# 4-bit (reduces VRAM ~4x)
model, tokenizer = hle.load_model("olmo-hybrid-7b", load_in_4bit=True)
```

### Get Model Information

```python
from hybridllm_eval.models import print_model_summary

print_model_summary("qwen3.5-4b")
```

Output:
```
============================================================
  Model: qwen3.5-4b
============================================================
  HuggingFace ID: Qwen/Qwen3.5-4B
  Architecture: hybrid_gdn
  Max context: 32,768 tokens
  VRAM (fp16/bf16): ~12 GB
  Recommended batch size: 8
  Trust remote code: False
  Notes: GDN 3:1, thinking mode off by default, instruct-tuned
============================================================
```

---

## Layer Composition

### Qwen3.5-4B (GDN 3:1)
```
Total layers: 40
Attention:    10 (every 4th layer)
Linear (GDN): 30 (75%)

Pattern: [L L L A L L L A L L L A ...]
```

### Nemotron-H-4B (Mamba2-dominant)
```
Total layers: 40
Attention:    4 (layers 0, 13, 26, 39)
Linear (Mamba2): 36 (90%)

Pattern: [A L L L ... L A L L ... L A L L ... L A]
```

### OLMo-Hybrid-7B (GDN 3:1)
```
Total layers: 28
Attention:    7 (every 4th layer)
Linear (GDN): 21 (75%)

Pattern: [L L L A L L L A L L L A ...]
```

Use `scripts/inspect_layers.py` to see exact layer-by-layer breakdown.

---

## Model Selection Guide

### For Standard Benchmarks (HellaSwag, ARC, GSM8K)
- **Hybrid**: `qwen3.5-4b`, `olmo-hybrid-7b`
- **Transformer**: `olmo-3-7b`, `llama-3.2-3b`

### For Long-Context Tasks (RULER, LongBench)
- **Hybrid**: `qwen3.5-4b` (32K), `nemotron-h-4b` (128K)
- **Transformer**: `olmo-3-7b-instruct` (8K)

### For Reasoning Tasks (GSM8K, ARC-Challenge)
- **Hybrid**: `olmo-hybrid-think-sft-7b`, `nemotron-h-8b`
- **Transformer**: `olmo-3-7b-think`

### For Architecture Comparison
- **Controlled Pair**: `olmo-hybrid-7b` + `olmo-3-7b`
  - Same training data, same size, only architecture differs

### For Limited VRAM (<16 GB)
- **Best Choice**: `qwen3.5-2b` (8 GB)
- **With 8-bit**: Any 4B model (~6-8 GB)
- **With 4-bit**: Any 7B model (~5-7 GB)

---

## Adding New Models

To add a new model to the registry:

1. **Edit `hybridllm_eval/models/registry.py`**:
   ```python
   "your-model-name": {
       "hf_id": "org/model-id",
       "trust_remote_code": True/False,
       "dtype": torch.bfloat16,
       "arch_type": "hybrid_gdn" | "hybrid_mamba2" | "transformer",
       "max_context_length": 8192,
       "vram_requirement_gb": 12,
       "recommended_batch_size": 4,
       "notes": "Model description",
   }
   ```

2. **Update benchmark scripts** (`benchmarks/run_lm_eval.sh`):
   - Add case statement for model name mapping

3. **Document in `docs/models.md`** (this file)

4. **Test loading and layer inspection**:
   ```bash
   python scripts/test_model.py --model your-model-name --inspect-layers
   ```
