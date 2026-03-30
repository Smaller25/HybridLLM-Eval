"""
Text generation utilities with support for thinking models.
"""

import torch


def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    do_sample: bool = False,
) -> str:
    """
    Generate text from prompt using the model.

    Handles special cases:
    - Qwen thinking mode: Strips <think>...</think> blocks
    - OLMo Think models: Strips <think>...</think> blocks

    Args:
        model: Loaded HuggingFace model
        tokenizer: Corresponding tokenizer
        prompt: Input prompt
        max_new_tokens: Maximum tokens to generate (use 256+ for Think models)
        temperature: Sampling temperature (1.0 for greedy)
        do_sample: Whether to use sampling (False for greedy)

    Returns:
        Generated text (new tokens only, special tokens stripped)
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            use_cache=True,  # KV cache for generation efficiency
        )

    # Decode only the new tokens
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Handle thinking mode: extract answer after </think> tag
    # Used by: Qwen3.5 (thinking mode), OLMo-Think models
    if "</think>" in response:
        response = response.split("</think>", 1)[1].strip()

    return response


def batch_generate(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    do_sample: bool = False,
    batch_size: int = 8,
) -> list[str]:
    """
    Generate text for multiple prompts in batches.

    Args:
        model: Loaded HuggingFace model
        tokenizer: Corresponding tokenizer
        prompts: List of input prompts
        max_new_tokens: Maximum tokens to generate per prompt
        temperature: Sampling temperature
        do_sample: Whether to use sampling
        batch_size: Number of prompts to process at once

    Returns:
        List of generated texts (same order as prompts)
    """
    results = []
    device = next(model.parameters()).device

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]

        # Tokenize with padding
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=tokenizer.model_max_length,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                use_cache=True,
            )

        # Decode each output
        for j, output in enumerate(outputs):
            # Extract new tokens only
            prompt_len = inputs["input_ids"][j].shape[0]
            new_tokens = output[prompt_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            # Handle thinking mode
            if "</think>" in response:
                response = response.split("</think>", 1)[1].strip()

            results.append(response)

    return results
