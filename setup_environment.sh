#!/bin/bash
# ============================================================
# HybridLLM-Eval Environment Setup Script
#
# CRITICAL: Installation order MUST be preserved exactly!
# Works on: RunPod, KISTI Neuron, local GPU systems
#
# Usage: bash setup_environment.sh
# ============================================================

set -e

echo "=========================================="
echo "  HybridLLM-Eval Environment Setup"
echo "=========================================="

# Detect platform
if [ -f "/etc/nv-tensorrt-repo-ubuntu2204-cuda12.1-trt8.6.1.6-ga-20230621/version.txt" ]; then
    PLATFORM="runpod"
    echo "Platform: RunPod (detected)"
elif [ -d "/apps/applications" ]; then
    PLATFORM="kisti"
    echo "Platform: KISTI Neuron (detected)"
else
    PLATFORM="local"
    echo "Platform: Local (assumed)"
fi

# Check GPU
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | head -n 1)
    echo "GPU: $GPU_NAME"
else
    echo "WARNING: nvidia-smi not found. GPU detection skipped."
fi

echo ""

# ============================================================
# Environment Variables
# ============================================================
echo "Setting environment variables..."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=~/models_cache
export TRANSFORMERS_CACHE=~/models_cache

# Persist to shell config (if not already there)
SHELL_RC=""
if [ -f ~/.bashrc ]; then
    SHELL_RC=~/.bashrc
elif [ -f ~/.zshrc ]; then
    SHELL_RC=~/.zshrc
fi

if [ -n "$SHELL_RC" ]; then
    if ! grep -q "PYTORCH_CUDA_ALLOC_CONF" "$SHELL_RC"; then
        echo "" >> "$SHELL_RC"
        echo "# HybridLLM-Eval environment" >> "$SHELL_RC"
        echo "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" >> "$SHELL_RC"
        echo "export HF_HOME=~/models_cache" >> "$SHELL_RC"
        echo "export TRANSFORMERS_CACHE=~/models_cache" >> "$SHELL_RC"
        echo "✓ Environment variables added to $SHELL_RC"
    fi
fi

# ============================================================
# 1. Clean existing packages
# ============================================================
echo ""
echo "[1/8] Cleaning existing packages..."
pip uninstall -y torch torchvision torchaudio triton flash-linear-attention fla-core flash-attn 2>/dev/null || true
pip cache purge

# ============================================================
# 2. PyTorch Nightly (CUDA 12.4) - torch ONLY first!
# ============================================================
echo ""
echo "[2/8] Installing PyTorch Nightly (CUDA 12.4)..."
echo "⚠️  This is a large download (~2.5 GB)"
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu124

# ============================================================
# 3. torchvision/torchaudio (--no-deps critical!)
# ============================================================
echo ""
echo "[3/8] Installing torchvision/torchaudio (--no-deps)..."
pip install --pre torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu124 --no-deps

# ============================================================
# 4. Triton 3.2.0 (3.1.0 causes Nemotron errors)
# ============================================================
echo ""
echo "[4/8] Installing Triton 3.2.0..."
pip install triton==3.2.0

# ============================================================
# 5. Core Dependencies
# ============================================================
echo ""
echo "[5/8] Installing core dependencies..."
pip install einops ninja datasets transformers numpy psutil tqdm accelerate platformdirs

# ============================================================
# 6. Flash-Linear-Attention (MUST be last, --no-deps critical!)
# ============================================================
echo ""
echo "[6/8] Installing Flash-Linear-Attention..."
echo "⚠️  This compiles CUDA kernels and may take 5-10 minutes"
pip install -U --no-build-isolation \
    git+https://github.com/fla-org/flash-linear-attention \
    --no-deps

# ============================================================
# 7. Flash Attention 2 (optional, for standard transformers)
# ============================================================
echo ""
echo "[7/8] Installing Flash Attention 2 (optional)..."
pip install flash-attn --no-build-isolation || echo "⚠️  Flash Attention 2 install failed (optional, continuing...)"

# ============================================================
# 8. LM Evaluation Harness
# ============================================================
echo ""
echo "[8/8] Installing LM Evaluation Harness..."
pip install lm-eval

# ============================================================
# Verification
# ============================================================
echo ""
echo "=========================================="
echo "  Verifying Installation"
echo "=========================================="

python << 'EOF'
import sys

def check_package(name, import_name=None, version_attr="__version__"):
    """Check if package is installed and print version."""
    if import_name is None:
        import_name = name
    try:
        mod = __import__(import_name)
        version = getattr(mod, version_attr, "unknown")
        print(f"✓ {name}: {version}")
        return True
    except Exception as e:
        print(f"✗ {name}: {e}")
        return False

# Critical packages
critical_ok = True
critical_ok &= check_package("PyTorch", "torch")
critical_ok &= check_package("Triton", "triton")
critical_ok &= check_package("Transformers", "transformers")
critical_ok &= check_package("LM Eval", "lm_eval", version_attr="__version__")

# Check CUDA
try:
    import torch
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
except Exception as e:
    print(f"✗ CUDA check failed: {e}")
    critical_ok = False

# Optional packages
print("\nOptional packages:")
check_package("Flash-Linear-Attention", "fla")
check_package("Flash Attention 2", "flash_attn")

# HybridLLM-Eval package
print("\nHybridLLM-Eval package:")
try:
    import hybridllm_eval
    print(f"✓ hybridllm_eval: {hybridllm_eval.__version__}")
    print(f"  Available models: {len(hybridllm_eval.MODEL_REGISTRY)}")
except Exception as e:
    print(f"⚠️  hybridllm_eval: {e}")
    print(f"  Run: pip install -e . (from repository root)")

print("\n" + "="*60)
if critical_ok:
    print("✅ All critical packages installed successfully!")
    print("⚠️  Some optional packages may have warnings (expected)")
else:
    print("❌ Some critical packages failed to install")
    print("   Review errors above and retry")
    sys.exit(1)
EOF

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Install package:     pip install -e ."
echo "  2. Test model loading:  python scripts/test_model.py --model qwen3.5-4b"
echo "  3. Run benchmarks:      bash benchmarks/run_lm_eval.sh"
echo ""
echo "Documentation: docs/installation.md"
echo ""
