"""Driver: run greedy / beam-8 / best-first / MCTS on a holdout theorem set and
emit the comparison table the feasibility report needs.

Cluster usage:
  python -m evaluation.search.run_search \
      --ckpt checkpoints/lean_hrm_S --holdout /minif2f/test.jsonl \
      --methods greedy,beam,best_first,mcts --max-theorems 200 --out results.json

CPU wiring self-check (no checkpoint, no Lean):
  python -m evaluation.search.run_search --selfcheck

Each theorem is attempted by every method under a matched model-call budget; we
record solve rate, avg proof length, avg model calls, avg tactic applications, and
wall time. Search runs sequentially over theorems (the policy is a single GPU
model); Lean is CPU-only so a per-theorem time cap bounds the eval. Found proofs
are re-verified with a whole-file check when a real Lean checker is used.
"""
import argparse
import json
import time
from pathlib import Path

from evaluation.search.algorithms import SearchConfig, ALGORITHMS


def load_holdout(path, max_theorems=None):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        stmt = o.get("statement") or o.get("formal_statement") or o.get("goal")
        name = o.get("name") or o.get("id") or f"thm_{len(rows)}"
        if stmt:
            rows.append({"name": name, "statement": stmt})
        if max_theorems and len(rows) >= max_theorems:
            break
    return rows


def run(policy, checker, theorems, methods, cfg, verify=False):
    per_method = {m: [] for m in methods}
    for i, thm in enumerate(theorems):
        root = None
        try:
            root = checker.root(thm)
        except Exception as e:
            print(f"  [{i}] {thm.get('name')}: root failed: {e}")
        for m in methods:
            t0 = time.perf_counter()
            if root is None:
                res = ALGORITHMS[m](policy, checker, thm, cfg)  # let checker.root raise/record
            else:
                res = ALGORITHMS[m](policy, checker, thm, cfg)
            dt = time.perf_counter() - t0
            solved = res.solved
            if solved and verify and hasattr(checker, "verify_full"):
                solved = checker.verify_full(thm, res.proof)
            per_method[m].append({
                "name": thm.get("name"), "solved": solved, "proof_len": len(res.proof),
                "model_calls": res.model_calls, "tactic_apps": res.tactic_apps,
                "nodes": res.nodes, "seconds": dt,
            })
    return per_method


def summarize(per_method):
    table = {}
    for m, records in per_method.items():
        n = len(records) or 1
        solved = [r for r in records if r["solved"]]
        table[m] = {
            "n": len(records),
            "solved": len(solved),
            "solve_rate": len(solved) / n,
            "avg_proof_len": (sum(r["proof_len"] for r in solved) / len(solved)) if solved else 0.0,
            "avg_model_calls": sum(r["model_calls"] for r in records) / n,
            "avg_tactic_apps": sum(r["tactic_apps"] for r in records) / n,
            "avg_seconds": sum(r["seconds"] for r in records) / n,
        }
    return table


def print_table(table):
    order = ["greedy", "beam", "best_first", "mcts"]
    cols = ["solve_rate", "solved", "avg_proof_len", "avg_model_calls", "avg_tactic_apps", "avg_seconds"]
    print(f"\n{'method':<12}" + "".join(f"{c:>16}" for c in cols))
    print("-" * (12 + 16 * len(cols)))
    for m in [x for x in order if x in table] + [x for x in table if x not in order]:
        r = table[m]
        print(f"{m:<12}" + "".join(
            f"{r[c]:>16.3f}" if isinstance(r[c], float) else f"{r[c]:>16}" for c in cols))
    print("\nKey comparison (solve_rate): MCTS/best_first vs beam vs greedy — higher = search helps.")


def selfcheck():
    """Run the driver end-to-end on CPU with a scripted policy + stub checker."""
    import sys
    sys.path.insert(0, "scripts")
    from evaluation.search.checker import StubChecker
    from test_search import ScriptedPolicy
    theorems = [{"name": f"t{i}", "statement": ("t0", "t1", "t2")} for i in range(5)]

    class StubForThm(StubChecker):
        def root(self, thm):
            return super().root(thm["statement"])
    checker = StubForThm(distractors=())
    cfg = SearchConfig(k=4, beam_size=4, max_depth=8, num_sims=40, max_model_calls=64)
    per = run(ScriptedPolicy(), checker, theorems, list(ALGORITHMS), cfg)
    table = summarize(per)
    print_table(table)
    assert table["greedy"]["solve_rate"] == 0.0
    assert all(table[m]["solve_rate"] == 1.0 for m in ("beam", "best_first", "mcts"))
    print("\nselfcheck PASS: driver wiring correct (greedy 0%, search 100%).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--holdout")
    ap.add_argument("--methods", default="greedy,beam,best_first,mcts")
    ap.add_argument("--max-theorems", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--beam-size", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=10)
    ap.add_argument("--num-sims", type=int, default=48)
    ap.add_argument("--c-uct", type=float, default=1.2)
    ap.add_argument("--max-model-calls", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lean-version", default=None)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--wandb", action="store_true", help="Log the search comparison (solve-rate bars) to W&B.")
    ap.add_argument("--arch", default="hrm", help="Run label for W&B (hrm|transformer).")
    args = ap.parse_args()

    if args.selfcheck:
        selfcheck()
        return

    from evaluation.search.policy import TacticPolicy
    from evaluation.lean.checker import LeanInteractChecker

    policy = TacticPolicy.from_checkpoint(args.ckpt, device=args.device)
    checker = LeanInteractChecker(lean_version=args.lean_version)
    theorems = load_holdout(args.holdout, args.max_theorems)
    cfg = SearchConfig(k=args.k, beam_size=args.beam_size, max_depth=args.max_depth,
                       num_sims=args.num_sims, c_uct=args.c_uct,
                       max_model_calls=args.max_model_calls, temperature=args.temperature)
    methods = args.methods.split(",")
    print(f"Running {methods} on {len(theorems)} theorems (budget {cfg.max_model_calls} model calls)...")
    per = run(policy, checker, theorems, methods, cfg, verify=not args.no_verify)
    table = summarize(per)
    print_table(table)
    if args.out:
        Path(args.out).write_text(json.dumps({"table": table, "per_method": per}, indent=2))
        print(f"\nwrote {args.out}")

    if args.wandb:
        import os as _os
        import wandb
        wandb.init(
            project=_os.environ.get("WANDB_PROJECT", "hrm-lean-prover"),
            group=_os.environ.get("WANDB_RUN_GROUP") or None,
            name=f"search-{args.arch}-S-lean", job_type="search",
            settings=wandb.Settings(_disable_stats=True),
        )
        for m, r in table.items():
            wandb.log({f"search/{m}/{k}": v for k, v in r.items() if isinstance(v, (int, float))})
        wt = wandb.Table(columns=["method", "solve_rate", "avg_proof_len", "avg_model_calls", "avg_tactic_apps"])
        for m, r in table.items():
            wt.add_data(m, r["solve_rate"], r["avg_proof_len"], r["avg_model_calls"], r["avg_tactic_apps"])
        wandb.log({"search/comparison": wt,
                   "search/solve_rate_by_method": wandb.plot.bar(wt, "method", "solve_rate",
                                                                 title="Solve rate: greedy vs beam vs best-first vs MCTS")})
        wandb.finish()


if __name__ == "__main__":
    main()
