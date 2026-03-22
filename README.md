# HybridLLM-Eval

Evaluation framework for hybrid language models combining attention and linear (SSM-based) layers.

## Overview

**HybridLLM-Eval** provides infrastructure for loading, inspecting, and evaluating hybrid architectures alongside transformer baselines. It simplifies benchmarking models like Qwen3.5 (GDN), Nemotron-H (Mamba2), and OLMo Hybrid on standard and long-context tasks.

### Key Features

- **14 Pre-configured Models**: Qwen, Nemotron, OLMo (hybrid + transformer), Llama, Gemma
- **Architecture Inspection**: Automatic detection of attention vs. linear (SSM) layers
- **LM-Eval Integration**: Standard benchmarks (HellaSwag, ARC, GSM8K, etc.) and long-context tasks (RULER)
- **Think Model Support**: Special handling for Qwen/OLMo thinking models
- **One-Command Setup**: Handles complex dependency ordering (PyTorch Nightly, Triton 3.2.0, Flash-Linear-Attention)

## Quick Start

### Installation (3 commands)

```bash
git clone https://github.com/yourusername/HybridLLM-Eval.git
cd HybridLLM-Eval
bash setup_environment.sh  # Handles all dependencies in correct order
pip install -e .
```

### Load and Test a Model

```python
import hybridllm_eval as hle

# Load model
model, tokenizer = hle.load_model("qwen3.5-4b")

# Generate text
response = hle.generate_answer(model, tokenizer, "The capital of France is")
print(response)

# Inspect architecture
layer_map = hle.get_layer_type_map("qwen3.5-4b", model=model)
hle.print_layer_summary(layer_map)
```

### Run Benchmarks

```bash
# Standard benchmarks
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-hybrid-7b

# Long-context (RULER)
bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-4b
```

## Supported Models

| Model | Architecture | Context | VRAM | Notes |
|-------|-------------|---------|------|-------|
| **Qwen3.5-4B** | Hybrid GDN (3:1) | 32K | 12 GB | Thinking mode support |
| **Qwen3.5-2B** | Hybrid GDN (3:1) | 32K | 8 GB | Smaller variant |
| **Nemotron-H-4B** | Hybrid Mamba2 | 128K | 16 GB | Only 4 attn layers |
| **Nemotron-H-8B** | Hybrid Mamba2 | 128K | 24 GB | Reasoning model |
| **OLMo-Hybrid-7B** | Hybrid GDN (3:1) | 8K | 18 GB | Paired with OLMo-3 |
| **OLMo-Hybrid-Think-SFT-7B** | Hybrid GDN (3:1) | 8K | 18 GB | Extended reasoning |
| **OLMo-3-7B** | Transformer | 8K | 18 GB | Controlled baseline |
| **OLMo-3-7B-Think** | Transformer | 8K | 18 GB | Thinking variant |
| **Llama-3.2-3B** | Transformer | 8K | 10 GB | Size-matched baseline |
| **Gemma-3-4B** | Transformer | 8K | 12 GB | Size-matched baseline |

Full list: [docs/models.md](docs/models.md)

## Benchmarks

### Standard Tasks
- **General capabilities**: HellaSwag, ARC, Winogrande, TruthfulQA
- **Reasoning**: GSM8K
- **Recall-intensive**: DROP, LongBench (NarrativeQA, Qasper)

### Long-Context (RULER)
- Tests: 4K, 8K, 16K, 32K, 64K, 128K contexts
- Retrieval-focused tasks

See [docs/benchmarks.md](docs/benchmarks.md) for details.

## Documentation

- [Installation Guide](docs/installation.md) - Platform-specific setup (RunPod, KISTI, local)
- [Model Reference](docs/models.md) - All 14 models with technical details
- [Benchmarks Guide](docs/benchmarks.md) - Task categories, runtime, VRAM requirements
- [Troubleshooting](docs/troubleshooting.md) - Common issues and solutions

## Project Structure

```
HybridLLM-Eval/
├── hybridllm_eval/           # Core package
│   ├── models/               # Model registry, loading, inspection
│   └── utils/                # Generation utilities
├── benchmarks/               # LM-Eval scripts
├── scripts/                  # Helper tools
├── docs/                     # Documentation
├── examples/                 # Usage examples
└── setup_environment.sh      # One-command setup
```

## Usage Examples

### List Available Models

```python
import hybridllm_eval as hle

# List all models
print(hle.list_models())

# List by architecture
print(hle.list_models(arch_type="hybrid_gdn"))

# Get model groups
groups = hle.get_model_groups()
for arch, models in groups.items():
    print(f"{arch}: {models}")
```

### Inspect Layer Architecture

```bash
# Command-line
python scripts/inspect_layers.py --model olmo-hybrid-7b

# Python
import hybridllm_eval as hle

model, _ = hle.load_model("olmo-hybrid-7b")
layer_map = hle.get_layer_type_map("olmo-hybrid-7b", model=model)
hle.print_layer_summary(layer_map)
```

### Run Specific Benchmarks

```bash
# Single model, single task
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b --tasks hellaswag

# Multiple models, custom tasks
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b olmo-3-7b --tasks hellaswag,arc,gsm8k
```

## Installation Details

### Critical Dependency Order

**WARNING**: Installation order MUST be preserved! Use `setup_environment.sh`.

1. PyTorch Nightly (CUDA 12.4) - torch ONLY first
2. torchvision/torchaudio with `--no-deps`
3. Triton 3.2.0 (3.1.0 causes Nemotron errors)
4. Core dependencies (transformers, einops, etc.)
5. Flash-Linear-Attention with `--no-build-isolation --no-deps`
6. Flash Attention 2 (optional)
7. lm-eval

Why this matters: Flash-Linear-Attention has complex build dependencies that break if PyTorch isn't fully configured first.

### Platform-Specific Notes

- **RunPod**: Works out of the box (CUDA 12.4+)
- **KISTI Neuron**: Use `LD_LIBRARY_PATH="" git pull` to avoid conda conflicts
- **Local**: Requires CUDA 12.4+ and compatible GPU

See [docs/installation.md](docs/installation.md) for details.

## Contributing

Contributions welcome! To add a new model:

1. Add entry to `hybridllm_eval/models/registry.py`
2. Update benchmark scripts if needed
3. Add documentation to `docs/models.md`

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{hybridllm_eval,
  title={HybridLLM-Eval: Evaluation Framework for Hybrid Language Models},
  author={HybridLLM-Eval Contributors},
  year={2026},
  url={https://github.com/yourusername/HybridLLM-Eval}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- **Qwen Team**: Qwen3.5 models (Alibaba Cloud)
- **NVIDIA**: Nemotron-H models
- **Allen Institute for AI**: OLMo models (hybrid and transformer)
- **Meta**: Llama 3.2
- **Google**: Gemma 3
- **EleutherAI**: lm-evaluation-harness
- **sustcsonglin**: Flash-Linear-Attention kernels
