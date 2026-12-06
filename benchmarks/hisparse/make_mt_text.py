#!/usr/bin/env python3
"""Write the source text for synthetic multi-turn conversations.

benchmarks/multi_turn cuts every conversation's context and user turns out of
plain text files. Its README downloads a book; this uses the GSM8K train and
test splits from the local Hugging Face cache instead (about 1.43M tokens with
the DeepSeek-V3.2 tokenizer), so nothing needs the internet.

Each conversation takes its own MT_PREFIX_TOKENS slice, so the text must hold
num_conversations * MT_PREFIX_TOKENS + MT_USER_TURNS * max turn tokens.

  python3 make_mt_text.py data/gsm8k_text.txt [--tokenizer MODEL_PATH]
"""

import argparse
import os

from datasets import load_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--tokenizer", help="print the token count with this tokenizer")
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for split in ("train", "test"):
            for r in load_dataset("openai/gsm8k", "main", split=split):
                f.write(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n")
    print(f"wrote {args.out}")
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
        n = len(tok.encode(open(args.out).read(), add_special_tokens=False))
        print(f"{n} tokens")


if __name__ == "__main__":
    main()
