"""
Model registry for hybrid LLM evaluation.

Supports:
- Qwen3.5 (GDN 3:1 hybrid)
- Nemotron-H (Mamba2 hybrid)
- OLMo Hybrid (GDN 3:1 hybrid) + Think variants
- OLMo-3 (Transformer baseline) + Think variants
- Llama 3.2, Gemma 3 (Transformer baselines)
"""

import torch

MODEL_REGISTRY = {
    # Qwen Hybrid (GDN 3:1)
    "qwen3.5-4b-base": {
        "hf_id": "Qwen/Qwen3.5-4B-Base",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_gdn",
        "max_context_length": 32768,
        "vram_requirement_gb": 12,
        "recommended_batch_size": 8,
        "notes": "Base model, preferred for research (no instruction tuning)",
    },
    "qwen3.5-4b": {
        "hf_id": "Qwen/Qwen3.5-4B",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_gdn",
        "max_context_length": 32768,
        "vram_requirement_gb": 12,
        "recommended_batch_size": 8,
        "notes": "GDN 3:1, thinking mode off by default, instruct-tuned",
    },
    "qwen3.5-2b": {
        "hf_id": "Qwen/Qwen3.5-2B",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_gdn",
        "max_context_length": 32768,
        "vram_requirement_gb": 8,
        "recommended_batch_size": 16,
        "notes": "Smaller variant for limited VRAM",
    },

    # Nemotron Hybrid (Mamba2)
    "nemotron-h-4b-base": {
        "hf_id": "nvidia/Nemotron-H-4B-Base-8K",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_mamba2",
        "max_context_length": 8192,
        "vram_requirement_gb": 12,
        "recommended_batch_size": 4,
        "notes": "8K ctx base model, requires Triton 3.2.0",
    },
    "nemotron-h-4b": {
        "hf_id": "nvidia/Nemotron-H-4B-Instruct-128K",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_mamba2",
        "max_context_length": 131072,
        "vram_requirement_gb": 16,
        "recommended_batch_size": 1,
        "notes": "Mamba2 dominant, only 4 attn layers, 128K ctx, requires trust_remote_code",
    },
    "nemotron-h-8b": {
        "hf_id": "nvidia/Nemotron-H-8B-Reasoning-128K",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_mamba2",
        "max_context_length": 131072,
        "vram_requirement_gb": 24,
        "recommended_batch_size": 1,
        "notes": "8B scale reasoning model, 128K ctx",
    },

    # OLMo Hybrid (GDN 3:1)
    "olmo-hybrid-7b": {
        "hf_id": "allenai/Olmo-Hybrid-7B",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_gdn",
        "max_context_length": 8192,
        "vram_requirement_gb": 18,
        "recommended_batch_size": 4,
        "notes": "Paired with OLMo-3 for controlled comparison",
    },
    "olmo-hybrid-think-sft-7b": {
        "hf_id": "allenai/OLMo-Hybrid-Think-SFT-7B",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "arch_type": "hybrid_gdn",
        "max_context_length": 8192,
        "vram_requirement_gb": 18,
        "recommended_batch_size": 2,
        "notes": "Think variant with extended reasoning traces, use max_new_tokens=256+",
    },

    # OLMo Transformer (Baseline)
    "olmo-3-7b": {
        "hf_id": "allenai/Olmo-3-1025-7B",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "transformer",
        "max_context_length": 8192,
        "vram_requirement_gb": 18,
        "recommended_batch_size": 4,
        "notes": "Controlled TF baseline, same data as OLMo Hybrid",
    },
    "olmo-3-7b-instruct": {
        "hf_id": "allenai/Olmo-3-1025-7B-Instruct",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "transformer",
        "max_context_length": 8192,
        "vram_requirement_gb": 18,
        "recommended_batch_size": 4,
        "notes": "Instruct-tuned version (may follow context better)",
    },
    "olmo-3-7b-think": {
        "hf_id": "allenai/OLMo-3-7B-Think",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "transformer",
        "max_context_length": 8192,
        "vram_requirement_gb": 18,
        "recommended_batch_size": 2,
        "notes": "Think variant with extended reasoning, use max_new_tokens=256+",
    },

    # Other Transformer Baselines
    "llama-3.2-3b": {
        "hf_id": "meta-llama/Llama-3.2-3B",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "transformer",
        "max_context_length": 8192,
        "vram_requirement_gb": 10,
        "recommended_batch_size": 8,
        "notes": "Size-matched TF baseline",
    },
    "gemma-3-4b": {
        "hf_id": "google/gemma-3-4b-it",
        "trust_remote_code": False,
        "dtype": torch.bfloat16,
        "arch_type": "transformer",
        "max_context_length": 8192,
        "vram_requirement_gb": 12,
        "recommended_batch_size": 8,
        "notes": "Size-matched TF baseline",
    },
}


def get_model_info(model_name: str) -> dict:
    """
    Get model configuration by short name.

    Args:
        model_name: Key from MODEL_REGISTRY (e.g. 'qwen3.5-4b')

    Returns:
        Model configuration dict

    Raises:
        ValueError: If model_name not found in registry
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name]


def list_models(arch_type: str | None = None) -> list[str]:
    """
    List available models, optionally filtered by architecture type.

    Args:
        arch_type: Filter by architecture ('hybrid_gdn', 'hybrid_mamba2', 'transformer')

    Returns:
        List of model names
    """
    if arch_type is None:
        return list(MODEL_REGISTRY.keys())
    return [
        name for name, cfg in MODEL_REGISTRY.items()
        if cfg["arch_type"] == arch_type
    ]


def get_model_groups() -> dict[str, list[str]]:
    """
    Get models grouped by architecture type.

    Returns:
        Dict mapping arch_type to list of model names
    """
    groups = {
        "hybrid_gdn": [],
        "hybrid_mamba2": [],
        "transformer": [],
    }
    for name, cfg in MODEL_REGISTRY.items():
        groups[cfg["arch_type"]].append(name)
    return groups
