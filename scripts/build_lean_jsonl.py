"""Build the Lean state->tactic SFT JSONL from l3lab/ntp-mathlib-instruct-st.

Emits the `{"instruction": <proof state>, "response": <next tactic>,
"condition": "direct"}` JSONL that scripts/prepare_sft_data.py consumes verbatim.
The instruction is the pretty-printed proof state (the text between
[STATE]...[/STATE]); the response is the next tactic (metadata['target'], which
is the clean tactic string).

Filtering (mirrors the dataset-prep research recommendations):
  * drop empty state/tactic;
  * drop no-op / low-information whole-proof tactics (aesop, simp_all, ...);
  * optional: drop steps from proofs with < --min-proof-steps steps (via declId);
  * dedup on whitespace-normalized (state, tactic);
  * length prefilter (char-based, or exact token-based if --tokenizer given);
  * n-gram decontamination vs a miniF2F statement file (if --minif2f given).

Offline: `--synthetic N` generates schema-faithful fake rows so the pipeline is
CPU-testable without the ~400MB download.

Examples:
  # cluster (full):
  python scripts/build_lean_jsonl.py --out /data/lean_jsonl --val-size 500 \
      --minif2f /minif2f/statements.jsonl --decontaminate
  # local smoke (offline):
  python scripts/build_lean_jsonl.py --out /tmp/lean_jsonl --synthetic 200
"""
import argparse
import json
import re
from pathlib import Path

STATE_RE = re.compile(r"\[STATE\](.*?)\[/STATE\]", re.DOTALL)

# Whole-proof-closing / low-information tactics we drop as SFT targets (they teach
# the policy little about step-by-step reasoning and inflate trivial accuracy).
NOOP_PREFIXES = ("aesop", "simp_all", "all_goals", "decide", "trivial", "rfl")


def extract(row):
    """Return (state, tactic, declId) from a row.

    Handles both the raw ntp-mathlib-instruct-st schema (prompt/completion/
    metadata) and an already-parsed row ({instruction, response}) so the same
    filtering can re-run over previously built JSONL (--source-jsonl).

    Note: the prompt preamble literally contains the string "[STATE]...[/STATE]"
    as instructions, so the *real* state is the LAST [STATE] block, not the first.
    """
    if "instruction" in row:  # already-parsed row (re-filter pass)
        return row["instruction"].strip(), row.get("response", "").strip(), row.get("declId", "")
    matches = STATE_RE.findall(row.get("prompt", ""))
    state = matches[-1].strip() if matches else ""
    meta = row.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta.replace("'", '"'))
        except Exception:
            meta = {}
    tactic = (meta.get("target") or "").strip()
    if not tactic:
        tactic = row.get("completion", "").replace("[/TAC]", "").strip()
    declId = meta.get("declId", "")
    return state, tactic, declId


def is_noop(tactic: str) -> bool:
    t = tactic.strip()
    return any(t == p or t.startswith(p + " ") or t.startswith(p + "\n") for p in NOOP_PREFIXES)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_minif2f_ngrams(path: str, n: int = 8):
    """Build a set of token n-grams from a miniF2F statement file (jsonl with a
    'statement'/'formal_statement' field, or plain text lines)."""
    grams = set()
    p = Path(path)
    texts = []
    if p.is_dir():
        files = list(p.rglob("*.jsonl")) + list(p.rglob("*.lean")) + list(p.rglob("*.txt"))
    else:
        files = [p]
    for f in files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    o = json.loads(line)
                    line = o.get("formal_statement") or o.get("statement") or o.get("goal") or ""
                except Exception:
                    pass
            texts.append(line)
    for t in texts:
        toks = norm(t).split()
        for i in range(len(toks) - n + 1):
            grams.add(" ".join(toks[i:i + n]))
    return grams


def contaminated(state: str, grams: set, n: int = 8) -> bool:
    toks = norm(state).split()
    for i in range(len(toks) - n + 1):
        if " ".join(toks[i:i + n]) in grams:
            return True
    return False


def iter_rows(args):
    if args.source_jsonl:
        with open(args.source_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    if args.synthetic:
        import random
        rnd = random.Random(args.seed)
        vocab = ["intro", "simp", "rw", "exact", "apply", "cases", "obtain", "use", "constructor", "ring"]
        for i in range(args.synthetic):
            decl = f"Mathlib.Test.{i // 5}"   # ~5 steps per proof
            state = (f"case h\nn : Nat\nh : n > {i % 7}\n"
                     f"⊢ ∃ k, k + {i % 3} = n + {rnd.randint(0, 5)}")
            tactic = f"{rnd.choice(vocab)} h{i % 4}"
            yield {"prompt": f"[STATE]\n{state}\n[/STATE]\n[TAC]",
                   "completion": f"{tactic}\n[/TAC]",
                   "metadata": {"target": tactic, "declId": decl, "split": "train"}}
        return

    from datasets import load_dataset
    ds = load_dataset(args.source, split="train", streaming=args.streaming)
    for i, row in enumerate(ds):
        if args.max_rows and i >= args.max_rows:
            break
        yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="l3lab/ntp-mathlib-instruct-st")
    ap.add_argument("--source-jsonl", default=None,
                    help="Re-filter an existing {instruction,response} JSONL (e.g. exact token-length filter with --tokenizer) instead of downloading.")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--synthetic", type=int, default=0, help="Offline: generate N fake rows.")
    ap.add_argument("--streaming", action="store_true", default=True)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=2000, help="Drop samples whose state+tactic exceed this (token proxy).")
    ap.add_argument("--tokenizer", default=None, help="If set, exact token-length filter instead of chars.")
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--min-proof-steps", type=int, default=0, help="Drop steps from proofs (declId) with fewer steps.")
    ap.add_argument("--minif2f", default=None, help="miniF2F statement file/dir for decontamination.")
    ap.add_argument("--decontaminate", action="store_true")
    args = ap.parse_args()

    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)

    grams = set()
    if args.decontaminate and args.minif2f:
        grams = load_minif2f_ngrams(args.minif2f)
        print(f"decontamination: {len(grams)} miniF2F n-grams loaded")
    elif args.decontaminate:
        print("WARNING: --decontaminate set but no --minif2f provided; skipping decontamination")

    # Pass 1: extract + per-declId step counts (for min-proof-steps).
    raw = []
    steps_per_decl = {}
    n_total = n_empty = 0
    for row in iter_rows(args):
        n_total += 1
        state, tactic, declId = extract(row)
        if not state or not tactic:
            n_empty += 1
            continue
        raw.append((state, tactic, declId))
        steps_per_decl[declId] = steps_per_decl.get(declId, 0) + 1

    # Pass 2: filter + dedup.
    seen = set()
    kept = []
    n_noop = n_short = n_long = n_decon = n_dup = 0
    for state, tactic, declId in raw:
        if is_noop(tactic):
            n_noop += 1
            continue
        if args.min_proof_steps and steps_per_decl.get(declId, 0) < args.min_proof_steps:
            n_short += 1
            continue
        if tok is not None:
            n_tokens = len(tok.encode(state).ids) + len(tok.encode(tactic).ids)
            if n_tokens > args.max_tokens:
                n_long += 1
                continue
        elif len(state) + len(tactic) > args.max_chars:
            n_long += 1
            continue
        if grams and contaminated(state, grams):
            n_decon += 1
            continue
        key = (norm(state), norm(tactic))
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        kept.append({"instruction": state, "response": tactic, "condition": "direct"})

    # Val split (deterministic).
    import random
    random.Random(args.seed).shuffle(kept)
    val_size = min(args.val_size, max(0, len(kept) // 10))
    val, train = kept[:val_size], kept[val_size:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"rows in={n_total} empty={n_empty} noop={n_noop} short_proof={n_short} "
          f"too_long={n_long} decon={n_decon} dup={n_dup}")
    print(f"kept={len(kept)} -> train={len(train)} val={len(val)}  written to {out}")


if __name__ == "__main__":
    main()
