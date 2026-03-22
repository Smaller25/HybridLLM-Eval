# Installation Guide

Platform-specific installation instructions for HybridLLM-Eval.

## Table of Contents

- [RunPod / Cloud GPU](#runpod--cloud-gpu)
- [KISTI Neuron](#kisti-neuron)
- [Local GPU System](#local-gpu-system)
- [Verification](#verification)
- [Common Issues](#common-issues)

---

## RunPod / Cloud GPU

**Recommended**: A100 40GB or H100 for full model support

### 1. Start Pod

```bash
# Select CUDA 12.4+ image
# Recommended: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
```

### 2. Clone Repository

```bash
cd ~/
git clone https://github.com/yourusername/HybridLLM-Eval.git
cd HybridLLM-Eval
```

### 3. Run Setup Script

```bash
bash setup_environment.sh
```

This will:
- Install PyTorch Nightly (CUDA 12.4)
- Install Triton 3.2.0
- Install Flash-Linear-Attention (compiles CUDA kernels, ~5-10 min)
- Install Flash Attention 2 (optional)
- Install lm-eval

### 4. Install Package

```bash
pip install -e .
```

### 5. Test

```bash
python scripts/test_model.py --model qwen3.5-2b --device-map auto
```

---

## KISTI Neuron

**Special considerations**: Module system, git library conflicts, SLURM

### 1. Load Modules

```bash
module purge
module load git/2.34.1
module load cuda/12.4
module load Miniconda/25.11.1
```

### 2. Create Conda Environment

```bash
conda create -n hybridllm python=3.11 -y
conda activate hybridllm
```

### 3. Clone Repository

```bash
cd /home01/$USER
git clone https://github.com/yourusername/HybridLLM-Eval.git
cd HybridLLM-Eval
```

**Note**: For git operations in conda environment, use:
```bash
LD_LIBRARY_PATH="" git pull origin main
```

Reason: conda/module libraries conflict with git.

### 4. Run Setup Script

```bash
bash setup_environment.sh
```

### 5. Install Package

```bash
pip install -e .
```

### 6. Work Directory Setup

KISTI requires jobs to run from `/scratch/`:

```bash
# Create scratch directory
mkdir -p /scratch/$USER/HybridLLM-Eval
cd /scratch/$USER/HybridLLM-Eval

# Copy benchmark scripts
cp -r /home01/$USER/HybridLLM-Eval/benchmarks .
cp -r /home01/$USER/HybridLLM-Eval/scripts .
```

### 7. Interactive Session (for testing)

```bash
salloc --partition=cas_v100_4 --nodes=1 --gres=gpu:1 --time=1:00:00
conda activate hybridllm
python /home01/$USER/HybridLLM-Eval/scripts/test_model.py --model qwen3.5-2b
```

### 8. SLURM Job Script

```bash
#!/bin/bash
#SBATCH --job-name=hybrid_eval
#SBATCH --partition=cas_v100_4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=eval_%j.out
#SBATCH --error=eval_%j.err

module purge
module load cuda/12.4
module load Miniconda/25.11.1

conda activate hybridllm

cd /scratch/$USER/HybridLLM-Eval

# Run benchmarks
bash benchmarks/run_lm_eval.sh --models qwen3.5-4b
```

---

## Local GPU System

**Requirements**: CUDA 12.4+, NVIDIA GPU with 8GB+ VRAM

### 1. Check CUDA Version

```bash
nvcc --version
nvidia-smi
```

Must be CUDA 12.4 or higher.

### 2. Clone Repository

```bash
cd ~/code  # or your preferred directory
git clone https://github.com/yourusername/HybridLLM-Eval.git
cd HybridLLM-Eval
```

### 3. Create Virtual Environment (recommended)

```bash
python3.11 -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### 4. Run Setup Script

```bash
bash setup_environment.sh
```

### 5. Install Package

```bash
pip install -e .
```

### 6. Test

```bash
python scripts/test_model.py --model qwen3.5-2b
```

---

## Verification

After installation, verify everything works:

### Check Imports

```python
import torch
import triton
import transformers
import lm_eval
import hybridllm_eval as hle

print(f"PyTorch: {torch.__version__}")
print(f"Triton: {triton.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print(f"HybridLLM-Eval: {hle.__version__}")
```

### Check Flash-Linear-Attention

```python
try:
    import fla
    print(f"Flash-Linear-Attention: {fla.__version__}")
except ImportError:
    print("Flash-Linear-Attention: Not installed")
```

### Check Flash Attention 2

```python
try:
    import flash_attn
    print(f"Flash Attention 2: {flash_attn.__version__}")
except ImportError:
    print("Flash Attention 2: Not installed (optional)")
```

### Test Model Loading

```bash
python scripts/test_model.py --model qwen3.5-2b --prompt "Hello, world!"
```

Expected output:
```
[load_model] Loading qwen3.5-2b from Qwen/Qwen3.5-2B
...
[load_model] ✓ Loaded successfully
  Parameters: 2.xxB
  Device: cuda:0
  VRAM allocated: ~8.xx GB
```

---

## Common Issues

### 1. Triton Version Conflict

**Error**: `CUDA error: invalid device function` with Nemotron models

**Solution**: Ensure Triton 3.2.0 is installed (NOT 3.1.0):
```bash
pip uninstall triton
pip install triton==3.2.0
```

### 2. Flash-Linear-Attention Build Failure

**Error**: Build fails during setup

**Common causes**:
- PyTorch not installed first
- Wrong installation flags

**Solution**: Follow exact setup script order. If failed, clean and retry:
```bash
pip uninstall -y flash-linear-attention fla-core
pip cache purge
bash setup_environment.sh
```

### 3. CUDA Out of Memory

**Error**: `torch.cuda.OutOfMemoryError`

**Solutions**:
- Use smaller model (qwen3.5-2b instead of qwen3.5-4b)
- Use quantization:
  ```python
  model, tokenizer = hle.load_model("qwen3.5-4b", load_in_8bit=True)
  ```
- Reduce batch size in benchmarks:
  ```bash
  # Edit run_lm_eval.sh, change BATCH_SIZE to 1
  ```

### 4. Import Error: No module named 'hybridllm_eval'

**Solution**: Install package in editable mode:
```bash
cd HybridLLM-Eval
pip install -e .
```

### 5. KISTI Git Library Conflict

**Error**: `git: symbol lookup error: /lib64/libk5crypto.so.3`

**Solution**: Clear LD_LIBRARY_PATH before git commands:
```bash
LD_LIBRARY_PATH="" git pull origin main
```

### 6. Long Context OOM (RULER)

**Error**: OOM during RULER evaluation

**Solution**: Limit context lengths:
```bash
# Edit run_lm_eval_ruler.sh to skip 64K/128K tests
# Or use smaller model with lower max context
```

---

## Environment Variables

The setup script automatically configures:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=~/models_cache
export TRANSFORMERS_CACHE=~/models_cache
```

These are added to `~/.bashrc` or `~/.zshrc` for persistence.

---

## Next Steps

- [Run your first benchmark](benchmarks.md)
- [Explore supported models](models.md)
- [Try the quick start example](../examples/quick_start.py)

---

## Getting Help

- Check [Troubleshooting Guide](troubleshooting.md)
- File an issue on GitHub
- Review error logs in `results/` directory
