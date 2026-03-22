"""
HybridLLM-Eval: Evaluation framework for hybrid language models.

This package provides tools for loading, inspecting, and evaluating hybrid
architectures (GDN, Mamba2) alongside transformer baselines.
"""

__version__ = "0.1.0"

from .models import (
    MODEL_REGISTRY,
    load_model,
    get_model_device,
    get_model_info,
    list_models,
    get_model_groups,
    inspect_layer_types,
    get_layer_type_map,
    print_layer_summary,
)
from .utils import generate_answer, batch_generate

__all__ = [
    # Model registry
    "MODEL_REGISTRY",
    "get_model_info",
    "list_models",
    "get_model_groups",
    # Model loading
    "load_model",
    "get_model_device",
    # Layer inspection
    "inspect_layer_types",
    "get_layer_type_map",
    "print_layer_summary",
    # Generation utilities
    "generate_answer",
    "batch_generate",
]
