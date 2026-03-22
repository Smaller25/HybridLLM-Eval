"""
Model loading utilities with enhanced diagnostics and low-memory options.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .registry import get_model_info


def load_model(
    model_name: str,
    device_map: str = "auto",
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    verbose: bool = True,
):
    """
    Load model and tokenizer by short name.

    Args:
        model_name: Key from MODEL_REGISTRY (e.g. 'qwen3.5-4b')
        device_map: HF device_map argument
        load_in_8bit: Use 8-bit quantization (reduces VRAM ~2x)
        load_in_4bit: Use 4-bit quantization (reduces VRAM ~4x)
        verbose: Print loading information

    Returns:
        (model, tokenizer) tuple

    Raises:
        ValueError: If model_name not found in registry
    """
    cfg = get_model_info(model_name)
    hf_id = cfg["hf_id"]

    if verbose:
        print(f"[load_model] Loading {model_name} from {hf_id}")
        print(f"  Architecture: {cfg['arch_type']}")
        print(f"  Max context: {cfg['max_context_length']:,} tokens")
        print(f"  VRAM (fp16/bf16): ~{cfg['vram_requirement_gb']} GB")
        print(f"  Notes: {cfg['notes']}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        hf_id,
        trust_remote_code=cfg["trust_remote_code"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Try to use Flash Attention 2 for memory efficiency (critical for long contexts)
    # Only for standard transformers - custom architectures (Qwen, Nemotron) may not be compatible
    use_fa2 = cfg["arch_type"] == "transformer"  # Only standard transformers

    # Build model loading kwargs
    model_kwargs = {
        "torch_dtype": cfg["dtype"],
        "device_map": device_map,
        "trust_remote_code": cfg["trust_remote_code"],
    }

    # Add quantization if requested
    if load_in_8bit:
        model_kwargs["load_in_8bit"] = True
        if verbose:
            print(f"[load_model] Using 8-bit quantization (VRAM ~{cfg['vram_requirement_gb'] // 2} GB)")
    elif load_in_4bit:
        model_kwargs["load_in_4bit"] = True
        if verbose:
            print(f"[load_model] Using 4-bit quantization (VRAM ~{cfg['vram_requirement_gb'] // 4} GB)")

    # Try Flash Attention 2 for standard transformers
    if use_fa2 and not (load_in_8bit or load_in_4bit):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                **model_kwargs,
                attn_implementation="flash_attention_2",
            )
            if verbose:
                print(f"[load_model] ✓ Using Flash Attention 2")
        except Exception as e:
            if verbose:
                print(f"[load_model] ⚠️  Flash Attention 2 failed ({type(e).__name__})")
                print(f"[load_model] Using default attention")
            model = AutoModelForCausalLM.from_pretrained(hf_id, **model_kwargs)
    else:
        if verbose and use_fa2:
            print(f"[load_model] Skipping Flash Attention 2 (quantization enabled)")
        elif verbose:
            print(f"[load_model] Skipping Flash Attention 2 (custom architecture: {cfg['arch_type']})")
        model = AutoModelForCausalLM.from_pretrained(hf_id, **model_kwargs)

    model.eval()

    # Print model info summary
    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[load_model] ✓ Loaded successfully")
        print(f"  Parameters: {total_params / 1e9:.2f}B")
        print(f"  Device: {get_model_device(model)}")

        # Estimate actual VRAM usage
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated() / 1e9
                print(f"  VRAM allocated: {allocated:.2f} GB")
        except Exception:
            pass

    return model, tokenizer


def get_model_device(model) -> torch.device:
    """Return the device of the first model parameter."""
    return next(model.parameters()).device


def print_model_summary(model_name: str):
    """
    Print detailed model information without loading the model.

    Args:
        model_name: Key from MODEL_REGISTRY
    """
    cfg = get_model_info(model_name)

    print(f"\n{'='*60}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")
    print(f"  HuggingFace ID: {cfg['hf_id']}")
    print(f"  Architecture: {cfg['arch_type']}")
    print(f"  Max context: {cfg['max_context_length']:,} tokens")
    print(f"  VRAM (fp16/bf16): ~{cfg['vram_requirement_gb']} GB")
    print(f"  Recommended batch size: {cfg['recommended_batch_size']}")
    print(f"  Trust remote code: {cfg['trust_remote_code']}")
    print(f"  Notes: {cfg['notes']}")
    print(f"{'='*60}\n")
