"""
Layer type mapping utilities for hybrid architectures.

Inspects model architecture and maps each layer index to its type:
  - "attention" : full self-attention
  - "linear"    : SSM-based (Mamba-2, GDN, DeltaNet, etc.)
  - "unknown"   : feed-forward only or unrecognized

Uses cross-platform cache directory for storing layer maps.
"""

import json
import os
from pathlib import Path

try:
    from platformdirs import user_cache_dir
    CACHE_DIR = Path(user_cache_dir("hybridllm_eval", "allenai")) / "layer_maps"
except ImportError:
    # Fallback if platformdirs not installed
    CACHE_DIR = Path.home() / ".cache" / "hybridllm_eval" / "layer_maps"


# Module class name substrings → layer type
_ATTENTION_KEYWORDS = ["attention", "attn", "selfatt", "mha"]
_LINEAR_KEYWORDS = ["mamba", "gdn", "deltanet", "ssm", "selective", "retention"]


def _classify_module(name: str, module_type: str) -> str | None:
    """
    Return 'attention' or 'linear' if the module name/type indicates a sequence
    mixer, else None.
    """
    mt = module_type.lower()
    n = name.lower()
    # Check linear first: GDN mixers are named "linear_attn", which also
    # contains "attn".
    for kw in _LINEAR_KEYWORDS:
        if kw in mt or kw in n:
            return "linear"
    for kw in _ATTENTION_KEYWORDS:
        if kw in mt or kw in n:
            return "attention"
    return None


def inspect_layer_types(model) -> dict:
    """
    Walk the model's named_modules to find per-layer types.

    Args:
        model: Loaded PyTorch model

    Returns:
        {
          "layer_count": N,
          "layers": [
            {"idx": 0, "type": "linear", "module_name": "...", "module_type": "..."},
            ...
          ],
          "attention_indices": [...],
          "linear_indices": [...],
          "unknown_indices": [...],
        }

    Raises:
        RuntimeError: If layer list cannot be located
    """
    # Try to locate top-level layer list
    layers = None
    for attr in ["model.layers", "layers", "transformer.h"]:
        try:
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part)
            layers = obj
            break
        except AttributeError:
            pass

    if layers is None:
        raise RuntimeError(
            "Could not locate layer list. "
            "Try inspecting model.named_modules() manually."
        )

    layer_info = []
    for idx, layer in enumerate(layers):
        layer_type = "unknown"
        matched_name = ""
        matched_type = ""
        for name, module in layer.named_modules():
            if name == "":
                continue  # skip the layer itself
            mt = type(module).__name__
            result = _classify_module(name, mt)
            # A linear mixer wins over an earlier attention-like match
            # (e.g. OLMo Hybrid registers "post_attention_layernorm"
            # before "linear_attn").
            if result == "linear" or (result == "attention" and layer_type == "unknown"):
                layer_type = result
                matched_name = name
                matched_type = mt
                if result == "linear":
                    break
        layer_info.append(
            {
                "idx": idx,
                "type": layer_type,
                "module_name": matched_name,
                "module_type": matched_type,
            }
        )

    attention_indices = [l["idx"] for l in layer_info if l["type"] == "attention"]
    linear_indices = [l["idx"] for l in layer_info if l["type"] == "linear"]
    unknown_indices = [l["idx"] for l in layer_info if l["type"] == "unknown"]

    result = {
        "layer_count": len(layer_info),
        "layers": layer_info,
        "attention_indices": attention_indices,
        "linear_indices": linear_indices,
        "unknown_indices": unknown_indices,
    }
    return result


def get_layer_type_map(model_name: str, model=None) -> dict:
    """
    Load cached layer type map from disk, or compute and cache it.

    Args:
        model_name: Model identifier (used as cache filename)
        model: If provided, compute map; if None, try loading from cache

    Returns:
        Layer type map dict (same as inspect_layer_types output)

    Raises:
        ValueError: If no cached map exists and no model provided
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{model_name}.json"

    if cache_path.exists() and model is None:
        with open(cache_path) as f:
            return json.load(f)

    if model is None:
        raise ValueError(
            f"No cached map for '{model_name}' and no model provided. "
            f"Pass model= or run layer inspection first."
        )

    layer_map = inspect_layer_types(model)
    with open(cache_path, "w") as f:
        json.dump(layer_map, f, indent=2)
    print(f"[layer_inspector] Saved layer map to {cache_path}")
    return layer_map


def print_layer_summary(layer_map: dict, model_name: str = ""):
    """
    Print human-readable layer composition summary.

    Args:
        layer_map: Output from inspect_layer_types()
        model_name: Optional model identifier for display
    """
    print(f"\n{'='*60}")
    if model_name:
        print(f"  Layer map: {model_name}")
    print(f"  Total layers : {layer_map['layer_count']}")
    print(f"  Attention    : {len(layer_map['attention_indices'])} layers → {layer_map['attention_indices']}")
    print(f"  Linear (SSM) : {len(layer_map['linear_indices'])} layers")
    if layer_map['unknown_indices']:
        print(f"  Unknown      : {layer_map['unknown_indices']}")
    print(f"{'='*60}\n")

    # ASCII visualization
    print("  Layer composition:")
    viz = "  ["
    for l in layer_map["layers"]:
        if l["type"] == "attention":
            viz += "A"
        elif l["type"] == "linear":
            viz += "L"
        else:
            viz += "?"
    viz += "]"
    print(viz)
    print()

    print("  Layer-by-layer:")
    for l in layer_map["layers"]:
        marker = " <-- ATTN" if l["type"] == "attention" else ""
        print(f"    [{l['idx']:3d}] {l['type']:10s}  ({l['module_name']} : {l['module_type']}){marker}")
