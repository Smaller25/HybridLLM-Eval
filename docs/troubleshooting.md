# Troubleshooting Guide

Common issues and solutions for HybridLLM-Eval.

## Installation Issues

### 1. Triton Version Conflict

**Symptom**:
```
RuntimeError: CUDA error: invalid device function
```
When loading Nemotron models.

**Cause**: Triton 3.1.0 incompatible with Nemotron Mamba2 kernels

**Solution**:
```bash
pip uninstall triton
pip install triton==3.2.0
```

**Verify**:
```python
import triton
print(triton.__version__)  # Should be 3.2.0
```

---

### 2. Flash-Linear-Attention Build Failure

**Symptom**:
```
ERROR: Failed building wheel for flash-linear-attention
```

**Common Causes**:
1. PyTorch not installed first
2. Wrong installation order
3. Missing CUDA compiler

**Solution 1**: Clean and reinstall with correct order
```bash
pip uninstall -y torch flash-linear-attention fla-core
pip cache purge
bash setup_environment.sh
```

**Solution 2**: Check CUDA compiler
```bash
nvcc --version  # Should match CUDA runtime version
```

**Solution 3**: Install from source with verbose output
```bash
pip install -v --no-build-isolation \
    git+https://github.com/fla-org/flash-linear-attention \
    --no-deps
```

---

### 3. PyTorch CUDA Version Mismatch

**Symptom**:
```
AssertionError: Torch not compiled with CUDA enabled
```
or
```
RuntimeError: CUDA driver version is insufficient
```

**Check versions**:
```python
import torch
print(torch.__version__)  # Should show +cu124
print(torch.version.cuda)  # Should be 12.4
print(torch.cuda.is_available())  # Should be True
```

**Solution**: Reinstall PyTorch Nightly
```bash
pip uninstall torch torchvision torchaudio
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu124
```

---

### 4. Import Error: No module named 'hybridllm_eval'

**Symptom**:
```python
ImportError: No module named 'hybridllm_eval'
```

**Solution**: Install package in editable mode
```bash
cd HybridLLM-Eval
pip install -e .
```

**Verify**:
```python
import hybridllm_eval
print(hybridllm_eval.__version__)
```

---

## Model Loading Issues

### 5. CUDA Out of Memory (OOM)

**Symptom**:
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solution 1**: Use smaller model
```python
# Instead of qwen3.5-4b, use:
model, tokenizer = hle.load_model("qwen3.5-2b")
```

**Solution 2**: Use quantization
```python
# 8-bit (reduces VRAM ~2x)
model, tokenizer = hle.load_model("qwen3.5-4b", load_in_8bit=True)

# 4-bit (reduces VRAM ~4x)
model, tokenizer = hle.load_model("olmo-hybrid-7b", load_in_4bit=True)
```

**Solution 3**: Use CPU for inspection
```python
# For layer inspection only (no generation)
model, tokenizer = hle.load_model("olmo-hybrid-7b", device_map="cpu")
```

**Solution 4**: Clear GPU cache
```python
import torch
torch.cuda.empty_cache()
import gc; gc.collect()
```

---

### 6. Trust Remote Code Error

**Symptom**:
```
ValueError: Loading this model requires you to execute code in the model repository
```

**Affected Models**: Nemotron, OLMo-Hybrid

**Solution**: Already handled automatically by registry. If manual loading:
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "nvidia/Nemotron-H-4B-Instruct-128K",
    trust_remote_code=True  # Required
)
```

---

### 7. Model Download Stuck

**Symptom**: Download hangs at "Fetching N files"

**Solution 1**: Set download timeout
```bash
export HF_HUB_DOWNLOAD_TIMEOUT=300
```

**Solution 2**: Use resume mode
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B",
    resume_download=True
)
```

**Solution 3**: Download manually
```bash
# Using huggingface-cli
pip install huggingface_hub[cli]
huggingface-cli download Qwen/Qwen3.5-4B
```

---

## Generation Issues

### 8. Thinking Mode Not Stripping

**Symptom**: Response contains `<think>...</think>` blocks

**Expected Behavior**: `generate_answer()` should auto-strip thinking blocks

**Debug**:
```python
response = hle.generate_answer(model, tokenizer, prompt)
print(repr(response))  # Should not contain '</think>'
```

**Manual Fix**:
```python
if "</think>" in response:
    response = response.split("</think>", 1)[1].strip()
```

---

### 9. Generation Very Slow

**Symptom**: Generation takes >30 seconds for 50 tokens

**Cause**: KV cache disabled

**Solution**: Ensure `use_cache=True` (default in `generate_answer()`)
```python
# Correct (fast)
response = hle.generate_answer(model, tokenizer, prompt)

# Incorrect (slow) - don't do this
out = model.generate(**inputs, use_cache=False)
```

---

### 10. Empty or Gibberish Output

**Symptom**: Model generates empty string or nonsense

**Debug Steps**:

1. **Check tokenizer**:
   ```python
   print(tokenizer.pad_token)  # Should be set
   print(tokenizer.eos_token)  # Should be set
   ```

2. **Check input encoding**:
   ```python
   inputs = tokenizer(prompt, return_tensors="pt")
   print(inputs["input_ids"].shape)  # Should be (1, N) where N > 0
   ```

3. **Try longer generation**:
   ```python
   response = hle.generate_answer(
       model, tokenizer, prompt,
       max_new_tokens=100  # Increase from default 50
   )
   ```

4. **Check for special tokens**:
   ```python
   response = hle.generate_answer(model, tokenizer, prompt)
   print(repr(response))  # Look for unwanted special tokens
   ```

---

## Benchmark Issues

### 11. Batch Size Index Error

**Symptom**:
```
RuntimeError: CUDA error: invalid configuration argument
```
During long-context evaluation.

**Cause**: 32-bit indexing overflow (context_length × batch_size > 32K)

**Solution**: Use `batch_size=1` (automatically done by benchmark scripts)

**Manual Fix**:
```bash
# Edit run_lm_eval.sh
lm_eval --model hf \
    --model_args "pretrained=...,max_batch_size=1" \
    --batch_size 1  # Force batch size to 1
```

---

### 12. Task Not Found Error

**Symptom**:
```
ValueError: Task 'xyz' not found
```

**Check available tasks**:
```bash
lm_eval --tasks list
```

**Common typos**:
- `ai2_arc` not `arc` (correct: `ai2_arc`)
- `truthfulqa_mc2` not `truthfulqa` (correct: `truthfulqa_mc2`)

---

### 13. LongBench Import Error

**Symptom**:
```
ModuleNotFoundError: No module named 'jieba'
```

**Solution**: Install LongBench dependencies
```bash
pip install jieba fuzzywuzzy rouge
```

---

### 14. RULER OOM on Large Context

**Symptom**: OOM when running RULER with 64K or 128K context

**Solution 1**: Skip large contexts
```bash
# Manually edit run_lm_eval_ruler.sh to remove 64K/128K tests
# Or use smaller model with lower max context
bash benchmarks/run_lm_eval_ruler.sh --models qwen3.5-2b  # Max 32K
```

**Solution 2**: Use A100 80GB or H100
```bash
# Check GPU memory
nvidia-smi
# Need at least 80 GB for 128K context
```

---

## KISTI-Specific Issues

### 15. Git Library Conflict

**Symptom**:
```
git: symbol lookup error: /lib64/libk5crypto.so.3: undefined symbol
```

**Cause**: conda/module libraries conflict with git

**Solution**: Clear LD_LIBRARY_PATH before git commands
```bash
LD_LIBRARY_PATH="" git pull origin main
LD_LIBRARY_PATH="" git status
```

**Permanent Fix**: Add to `~/.bashrc`
```bash
alias git='LD_LIBRARY_PATH="" git'
```

---

### 16. SLURM Job Fails from Home Directory

**Symptom**: `sbatch` fails with permission error

**Cause**: KISTI requires jobs to run from `/scratch/`

**Solution**: Copy to scratch and submit from there
```bash
mkdir -p /scratch/$USER/HybridLLM-Eval
cd /scratch/$USER/HybridLLM-Eval
cp -r /home01/$USER/HybridLLM-Eval/benchmarks .
sbatch job.sh  # Now works
```

---

### 17. Module Load Conflicts

**Symptom**: `module load` fails with dependency errors

**Solution**: Start fresh
```bash
module purge
module load git/2.34.1
module load cuda/12.4
module load Miniconda/25.11.1
```

---

## Layer Inspection Issues

### 18. Layer Map Not Found

**Symptom**:
```
ValueError: No cached map for 'qwen3.5-4b' and no model provided
```

**Solution**: Compute layer map
```python
model, _ = hle.load_model("qwen3.5-4b", device_map="cpu")
layer_map = hle.get_layer_type_map("qwen3.5-4b", model=model)
```

Or use script:
```bash
python scripts/inspect_layers.py --model qwen3.5-4b --device-map cpu
```

---

### 19. Unknown Layer Types

**Symptom**: Layer map shows many "unknown" layers

**Cause**: New architecture not recognized by keywords

**Solution**: Add keywords to `hybridllm_eval/models/layer_inspector.py`:
```python
_ATTENTION_KEYWORDS = ["attention", "attn", "selfatt", "mha", "YOUR_KEYWORD"]
_LINEAR_KEYWORDS = ["mamba", "gdn", "deltanet", "ssm", "YOUR_KEYWORD"]
```

Then regenerate layer map with `--force`:
```bash
python scripts/inspect_layers.py --model your-model --force
```

---

## Performance Issues

### 20. Very Slow First Run

**Expected**: First run downloads models (~4-16 GB per model)

**Speed up**:
```bash
# Pre-download models
python scripts/download_models.py --models qwen3.5-4b olmo-hybrid-7b

# Or download all
python scripts/download_models.py --all
```

---

### 21. Repeated Memory Allocation

**Symptom**: Each evaluation run allocates new GPU memory

**Cause**: Model not properly unloaded

**Solution**: Add cleanup between runs
```python
import torch, gc
del model
torch.cuda.empty_cache()
gc.collect()
```

Benchmark scripts include 30-second delay for cleanup.

---

## Still Having Issues?

### Debug Checklist

1. **Verify installation**:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   python -c "import triton; print(triton.__version__)"
   python -c "import hybridllm_eval; print(hybridllm_eval.__version__)"
   ```

2. **Check GPU**:
   ```bash
   nvidia-smi
   # Look for CUDA version, available memory
   ```

3. **Test minimal example**:
   ```bash
   python scripts/test_model.py --model qwen3.5-2b --device-map cpu
   ```

4. **Enable verbose logging**:
   ```bash
   export TRANSFORMERS_VERBOSITY=debug
   export HF_HUB_VERBOSITY=debug
   ```

5. **Check error logs**:
   ```bash
   # SLURM jobs
   cat slurm-<jobid>.err

   # Benchmark runs
   ls results/lm_eval/*.log
   ```

### Getting Help

If you still encounter issues:

1. **Search existing issues**: [GitHub Issues](https://github.com/yourusername/HybridLLM-Eval/issues)
2. **Create new issue** with:
   - Error message (full traceback)
   - Platform (RunPod/KISTI/local)
   - GPU type and VRAM
   - Python, PyTorch, CUDA versions
   - Steps to reproduce

3. **Quick questions**: Use GitHub Discussions

---

## Common Error Messages Reference

| Error | Section |
|-------|---------|
| `CUDA error: invalid device function` | [#1 Triton Version](#1-triton-version-conflict) |
| `Failed building wheel for flash-linear-attention` | [#2 Flash-Linear-Attention](#2-flash-linear-attention-build-failure) |
| `Torch not compiled with CUDA` | [#3 PyTorch CUDA](#3-pytorch-cuda-version-mismatch) |
| `No module named 'hybridllm_eval'` | [#4 Import Error](#4-import-error-no-module-named-hybridllm_eval) |
| `CUDA out of memory` | [#5 OOM](#5-cuda-out-of-memory-oom) |
| `trust_remote_code` | [#6 Trust Remote Code](#6-trust-remote-code-error) |
| `CUDA error: invalid configuration argument` | [#11 Batch Size](#11-batch-size-index-error) |
| `git: symbol lookup error` | [#15 Git Library Conflict](#15-git-library-conflict) |
