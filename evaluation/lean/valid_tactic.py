"""Tactic-quality metrics for a trained checkpoint on a validation set.

Offline metrics (always available, no Lean — these are the Minimum Viable Result):
  * exact_match@1     : greedy tactic == gold tactic
  * contains_gold@k   : gold tactic appears among k sampled proposals
                        (its k-scaling is a search-headroom proxy: steep => search
                         has signal to exploit, flat => search cannot help)
  * parse_proxy_rate  : structural validity proxy (non-empty, balanced brackets,
                        tactic-like head) — a cheap stand-in for true Lean parsing

Real valid-tactic-rate (needs Lean + theorem statements in the val rows): if a row
has a 'statement', elaborate it and apply the greedy tactic via LeanInteract,
counting checker acceptance / goal progress.

Val JSONL rows: {"instruction": <state>, "response": <gold tactic>, ["statement": ...]}.

Usage:
  python -m evaluation.lean.valid_tactic --ckpt checkpoints/lean_hrm_S \
      --val /data/lean_jsonl/val.jsonl --k 8 --device cuda [--checker]
"""
import argparse
import json
from pathlib import Path


def parse_proxy_ok(tactic: str) -> bool:
    t = tactic.strip()
    if not t:
        return False
    for open_c, close_c in (("(", ")"), ("[", "]"), ("{", "}"), ("⟨", "⟩")):
        if t.count(open_c) != t.count(close_c):
            return False
    head = t.split()[0] if t.split() else ""
    return head[:1].isalpha() or head[:1] in "·⟨"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--checker", action="store_true", help="Also run real Lean valid-tactic-rate (needs statements).")
    ap.add_argument("--lean-version", default=None)
    args = ap.parse_args()

    from evaluation.search.policy import TacticPolicy
    policy = TacticPolicy.from_checkpoint(args.ckpt, device=args.device)

    rows = []
    for line in Path(args.val).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
        if args.max_rows and len(rows) >= args.max_rows:
            break

    checker = None
    if args.checker:
        from evaluation.lean.checker import LeanInteractChecker
        checker = LeanInteractChecker(lean_version=args.lean_version)

    n = exact = contains = parse_ok = 0
    checker_valid = checker_progress = checker_n = 0
    for r in rows:
        state, gold = r["instruction"], r["response"].strip()
        n += 1
        greedy = policy.propose(state, k=1, temperature=0.0, max_new_tokens=args.max_new_tokens)
        top1 = greedy[0].tactic if greedy else ""
        if top1 == gold:
            exact += 1
        if parse_proxy_ok(top1):
            parse_ok += 1
        cands = policy.propose(state, k=args.k, temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        if any(c.tactic == gold for c in cands):
            contains += 1

        if checker is not None and "statement" in r:
            try:
                root = checker.root(r)
                if root is not None:
                    checker_n += 1
                    res = checker.step(root, top1)
                    checker_valid += int(res.ok)
                    checker_progress += int(res.ok and not res.solved and res.state is not None)
            except Exception:
                pass

    print(f"n={n}")
    print(f"exact_match@1   = {exact/max(1,n):.4f}")
    print(f"contains_gold@{args.k} = {contains/max(1,n):.4f}")
    print(f"parse_proxy_rate = {parse_ok/max(1,n):.4f}")
    if checker is not None:
        print(f"lean_valid_rate  = {checker_valid/max(1,checker_n):.4f}  (n={checker_n})")
        print(f"lean_progress    = {checker_progress/max(1,checker_n):.4f}")


if __name__ == "__main__":
    main()
