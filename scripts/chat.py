#!/usr/bin/env python3
"""Interactive chat with a model from the registry or a HuggingFace model ID."""

import argparse
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HF_CACHE = "/home/work/models_cache"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="HuggingFace model ID or short name (e.g. olmo-3-7b-instruct-sft)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--system", type=str, default=None, help="Optional system prompt")
    args = parser.parse_args()

    # Resolve short names to HF IDs
    MODEL_MAP = {
        "olmo-3-7b-instruct-sft": "allenai/Olmo-3-7B-Instruct-SFT",
        "olmo-3-7b-instruct":     "allenai/Olmo-3-7B-Instruct",
        "olmo-hybrid-instruct":   "allenai/Olmo-Hybrid-Instruct-SFT-7B",
        "olmo-hybrid-7b":         "allenai/Olmo-Hybrid-7B",
        "olmo-3-7b":              "allenai/Olmo-3-1025-7B",
    }
    hf_id = MODEL_MAP.get(args.model, args.model)

    print(f"Loading {hf_id}...")
    tok = AutoTokenizer.from_pretrained(
        hf_id, trust_remote_code=True, cache_dir=HF_CACHE
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=True, cache_dir=HF_CACHE
    )
    print("Ready. Type 'quit' or Ctrl+C to exit, 'reset' to clear history.\n")

    history = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            history = []
            if args.system:
                history.append({"role": "system", "content": args.system})
            print("(history cleared)")
            continue

        history.append({"role": "user", "content": user_input})

        prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )

        response = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": response})
        print(f"Model: {response}\n")


if __name__ == "__main__":
    main()
