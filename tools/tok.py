#!/usr/bin/env python3
"""Turn a question into token ids for moe_prompt_ids, and turn output ids back into text.

  pip install tokenizers
  python3 tools/tok.py "What is Doom?"           -> ids to paste into: moe_prompt_ids "..."
  python3 tools/tok.py --decode "1234 5678 ..."  -> text
The tokenizer comes from Hugging Face (LiquidAI/LFM2.5-8B-A1B) the first time, then from its cache.
"""
import argparse
from tokenizers import Tokenizer

REPO = "LiquidAI/LFM2.5-8B-A1B"


def prompt_text(q, system=None, think=False):
    s = "<|startoftext|>"
    if system:
        s += f"<|im_start|>system\n{system}<|im_end|>\n"
    s += f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    # LFM2.5's template has no thinking switch; an empty think block makes it answer directly
    return s if think else s + "<think></think>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--system", default=None)
    ap.add_argument("--think", action="store_true", help="let the model think first (default: answer directly)")
    ap.add_argument("--tokenizer", default=None, help="path to a local tokenizer.json instead of downloading")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer) if a.tokenizer else Tokenizer.from_pretrained(REPO)
    if a.decode:
        print(tok.decode([int(x) for x in a.text.split()], skip_special_tokens=False))
    else:
        print(" ".join(map(str, tok.encode(prompt_text(a.text, a.system, a.think), add_special_tokens=False).ids)))


if __name__ == "__main__":
    main()
