"""Train a small byte-level BPE tokenizer for Lean proof states + tactics.

Rationale: HRM-Text's LMHead is *untied* (separate embed + output), so reusing a
152k-vocab general tokenizer would put ~84% of a hidden-512 model's parameters in
the embedding/output layers (verified). A ~16k Lean-specific BPE keeps embed+head
to ~36% and is far more token-efficient on Unicode-heavy proof states.

The 7 special tokens prepare_sft_data.py expects are injected as special tokens so
`token_to_id` resolves for each; vocab size then propagates automatically through
dataset_new.py (no model-code change).

Input: one or more JSONL files with 'instruction'/'response' fields (e.g. the
output of build_lean_jsonl.py). Output: a single tokenizer.json.

Example:
  python scripts/train_lean_tokenizer.py --corpus /data/lean_jsonl/train.jsonl \
      --vocab 16384 --out /data/lean_tokenizer/tokenizer.json
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# The special tokens prepare_sft_data.py references by default (Qwen-style names).
SPECIAL_TOKENS = [
    "<|im_start|>", "<|im_end|>", "<|box_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|quad_start|>", "<|quad_end|>",
]


def iter_text(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                if "instruction" in o:
                    yield o["instruction"]
                if "response" in o:
                    yield o["response"]
                if "text" in o:
                    yield o["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True, help="JSONL file(s) with instruction/response text.")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-frequency", type=int, default=2)
    args = ap.parse_args()

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # full byte coverage -> no UNK on any Unicode
    )
    texts = list(iter_text(args.corpus))
    print(f"training BPE (target vocab {args.vocab}) on {len(texts)} text spans...")
    tok.train_from_iterator(texts, trainer=trainer)

    # Verify every required special token resolves.
    missing = [t for t in SPECIAL_TOKENS if tok.token_to_id(t) is None]
    if missing:
        raise SystemExit(f"special tokens missing from vocab: {missing}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"vocab_size={tok.get_vocab_size(with_added_tokens=True)}  "
          f"specials OK  ->  {out}")


if __name__ == "__main__":
    main()
