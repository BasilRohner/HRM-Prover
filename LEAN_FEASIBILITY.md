# HRM-as-Lean-Tactic-Policy — 24h/A100 Feasibility Study

Runbook + report template for testing whether this repo's HRM-Text (architecture
**unmodified**) can be trained from scratch on Lean 4 proof data in ~24h on one
A100-80GB and yield a next-tactic policy that measurably benefits from search.

## Research question & honest framing

> Does HRM-Text learn a useful Lean proof policy that measurably benefits from
> search (MCTS > beam > greedy), suggesting HRM-style recurrence is a promising
> architecture for theorem proving?

A <500M from-scratch model in 24 A100-hours will **not** beat SOTA generalist
provers (ReProver 26.5% pass@1 with pretrained init + ~120 A100-h; DeepSeek-/Goedel-
Prover 50–90% at 7B–671B). "Beat SOTA" is answered by literature + analysis, not a
bake-off. **"Promising" is defined scientifically:** (1) HRM beats a size-matched
vanilla-transformer control under identical data/compute/search (the load-bearing
test — ARC-Prize showed HRM's *hierarchy* often adds little over a plain
transformer); (2) a clear search > greedy delta; (3) stable training, decreasing
val loss, syntactically valid tactics.

## What was built (all additive; HRM architecture untouched; `pretrain.py` untouched)

| File | Purpose |
|---|---|
| `models/attention_backends.py` | **SDPA** attention (prefix-LM varlen + KV-cache) — runs on A100/Ampere **and** CPU. FA3 is Hopper-only. |
| `models/layers.py`, `models/flash_attention_prefixlm_v2.py` | Guarded FA3 imports + `HRM_ATTN=sdpa\|fa3` dispatch (backward-compatible). |
| `simple_inference_engine.py` | `inference_load_checkpoint(..., device=)` (device-parametrized). |
| `config/arch/size/S.yaml` | ~46M model: hidden 512, 8 layers (4 H + 4 L), 8 heads. |
| `config/data/lean.yaml` | Data path stub. |
| `scripts/build_lean_jsonl.py` | ntp-mathlib-instruct-st → SFT JSONL (parse/dedup/decontaminate/length-filter; `--synthetic` offline; `--source-jsonl` refilter). |
| `scripts/train_lean_tokenizer.py` | ~16k byte-level Lean BPE + the 7 special tokens. |
| `evaluation/search/policy.py` | `TacticPolicy`: top-k tactics + sequence logprobs via the model's KV cache. |
| `evaluation/search/checker.py` | Checker protocol + `StubChecker` (CPU tests). |
| `evaluation/lean/checker.py` | `LeanInteractChecker` (real Lean, CPU-only, cluster). |
| `evaluation/search/algorithms.py` | greedy / beam-8 / best-first / MCTS (matched budget, logprob value, no live rollouts). |
| `evaluation/search/run_search.py` | Driver → comparison table. `--selfcheck` runs on CPU. |
| `evaluation/lean/valid_tactic.py` | exact@1, contains-gold@k, parse proxy, real Lean valid rate. |
| `scripts/eval_val_loss.py` | Offline val loss/accuracy (pretrain.py has no in-training eval). |
| `scripts/test_*.py`, `scripts/smoke_forward.py` | Unit/integration tests (below). |
| `scripts/run_cpu_smoke.sh` | Runs every CPU gate in order. |
| `pyproject.toml` + `scripts/*.sbatch` | uv env (torch via `cpu`/`gpu` extra) + SLURM jobs (no Docker). |

## Step 1 — Local CPU smoke (do this before booking GPU time)

```bash
source scripts/nixos_local_env.sh             # NixOS lib shim (libstdc++/zlib/openssl) + HRM_ATTN=sdpa
uv sync --extra cpu --extra dev               # small CPU torch wheel
uv run bash scripts/run_cpu_smoke.sh
```
This must end with **ALL CPU SMOKE CHECKS PASSED**. It covers:
- **G1** SDPA attention parity vs an independent reference (`< 1e-5`), incl. KV-cache.
- PrefixLM masking (only the tactic is supervised, incl. 1-token tactics).
- Multipack coverage (100% under the `max_sample_len ≤ global_batch_size` guard).
- **G2** full HRM path overfits a batch (SDPA, no NaN).
- All four search algorithms (greedy fails, beam/best-first/MCTS solve) + neural
  decoder logprob parity (KV-cache path == varlen path).
- Data pipeline: build → tokenizer (7 specials) → prepare → V1Dataset.

## Step 2 — Cluster: environment + data + Lean

```bash
bash scripts/setup_cluster.sh                           # uv sync --extra gpu --extra lean + elan + Lean + Mathlib + REPL
echo 'PATH=$HOME/.elan/bin:$PATH' >> .env
export HRM_ATTN=sdpa                                     # A100 = Ampere, no FA3 (also set in .env)

# Data (full): download -> filter -> tokenizer -> exact token filter -> prepare
uv run python scripts/build_lean_jsonl.py --out /data/lean_jsonl --val-size 500 \
    --minif2f /minif2f/test.jsonl --decontaminate
python scripts/train_lean_tokenizer.py --corpus /data/lean_jsonl/train.jsonl \
    --vocab 16384 --out /data/lean_tokenizer/tokenizer.json
python scripts/build_lean_jsonl.py --source-jsonl /data/lean_jsonl/train.jsonl \
    --tokenizer /data/lean_tokenizer/tokenizer.json --max-tokens 500 \
    --out /data/lean_jsonl_tf --val-size 500
python scripts/prepare_sft_data.py --train /data/lean_jsonl_tf/train.jsonl \
    --tokenizer /data/lean_tokenizer/tokenizer.json --output /data/lean_sft \
    --epochs <N> --context-size 513          # N MUST equal training `epochs`
python scripts/prepare_sft_data.py --train /data/lean_jsonl_tf/val.jsonl \
    --tokenizer /data/lean_tokenizer/tokenizer.json --output /data/lean_val --epochs 1 --context-size 513

# Lean (CPU-only): pin ONE toolchain matching the miniF2F repo, then prebuilt cache
pip install lean-interact          # elan/lake toolchain + `lake exe cache get` (minutes)
```
**G5:** verify a trivial theorem elaborates + a tactic applies via LeanInteract
before the full eval. Pin the Lean/mathlib toolchain end-to-end (states are
session-local; version drift breaks replay).

## Step 3 — Train (GPU canary → full run → control)

```bash
# Both architectures as a SLURM array (task 0 = HRM, task 1 = transformer control):
sbatch scripts/train.sbatch

# G3 canary (manual): run the same command directly and kill after ~50 steps to
# read tokens/sec from wandb and confirm training <= 13h.
HRM_ATTN=sdpa uv run torchrun --nproc_per_node=1 pretrain.py \
  arch/net@arch=hrm arch/size@arch=S data.path=/data/lean_sft \
  epochs=<N> global_batch_size=8192 lr=3e-4 lr_min_ratio=0.1 lr_warmup_steps=750 \
  ema=0.999 +checkpoint_path=/checkpoints/lean_hrm_S
```
Notes: `global_batch_size` is **tokens** (no grad accumulation in this repo);
override `lr_min_ratio=0.1` (default 1.0 = constant LR); checkpoints are **per
epoch** — size epochs so each is ~1–2h; run an external NaN watchdog on the wandb
loss (no training-loop edits). Target ~150–250k pairs so a ~46M model does not
overfit (the plan-doc's 20–50k floor is too small).

**SDPA training memory (measure at G3):** the SDPA backend builds a dense
`[T, T]` prefix-LM mask where `T = global_batch_size` (the packed token budget),
so attention memory scales with T². Start at `global_batch_size=8192` (≈256 MB
mask) and raise only if VRAM/throughput allow; if the canary is memory-bound or
slow, drop to 4096 (or shorten `--context-size`). Fallbacks if SDPA throughput is
inadequate on A100: add a FlashAttention-2 varlen backend (Ampere-compatible, same
two-pass prefix-LM trick) or a FlexAttention block-mask backend — both slot behind
the existing `HRM_ATTN` switch without touching the model.

**Control:** SLURM array task 1 (`arch/net@arch=transformer`, same size/data/hparams).

Mid-training **G4:** `uv run python scripts/eval_val_loss.py --ckpt /checkpoints/lean_hrm_S
--val-data /data/lean_val` — val loss must trend down and valid-tactic-rate > 0.

## Step 4 — Evaluate

```bash
ARCH=hrm sbatch scripts/eval.sbatch          # or ARCH=transformer; runs all three below
```
which runs (per arch):
```bash
# valid-tactic-rate + offline tactic quality (exact@1, contains-gold@k, parse proxy)
uv run python -m evaluation.lean.valid_tactic --ckpt /checkpoints/lean_hrm_S \
    --val /data/lean_jsonl_tf/val.jsonl --k 8 --device cuda --checker --lean-version <ver>

# greedy / beam-8 / best-first / MCTS on 200 miniF2F holdout (matched budget)
uv run python -m evaluation.search.run_search --ckpt /checkpoints/lean_hrm_S \
    --holdout /minif2f/test.jsonl --max-theorems 200 --out results/results_hrm.json
# repeat with the transformer control checkpoint -> results/results_transformer.json
```
**G6:** on 10 theorems confirm ordering (MCTS/best-first ≥ beam ≥ greedy) and
per-theorem time within cap before committing the full 200.

## Gates (measurable)

| Gate | When | Pass condition |
|---|---|---|
| G1 | before GPU | SDPA parity `< 1e-5` (in `run_cpu_smoke.sh`) |
| G2 | before GPU | HRM overfit converges, no NaN |
| G3 | first cluster action | 50-step canary trains; projected run ≤ 13h |
| G4 | mid-training | val loss ↓; valid-tactic-rate > 0 |
| G5 | before checker eval | pinned toolchain; trivial theorem verifies |
| G6 | before full search | ordering holds on 10 theorems, within time cap |

## Deliverables / report template

1. **Training report** — hyperparameters, runtime, GPU utilization, tokens seen,
   convergence (train/val loss curves), any instability.
2. **Metrics table** — train loss, val loss, exact-acc@1, top-5/contains-gold@k,
   valid-tactic-rate, proof-completion rate. (HRM and the transformer control.)
3. **Search comparison** — the `run_search` table for greedy / beam / best-first /
   MCTS at matched budget: solve rate, avg proof length, avg model calls, avg
   tactic applications, wall time — for HRM **and** the control.
4. **Failure analysis** — instability, invalid generations, common failure modes,
   search bottlenecks (Lean latency, model throughput).
5. **Recommendation** — one of {continue this direction / requires architectural
   modification / not promising with current HRM}, grounded in: (a) HRM-vs-control
   delta, (b) search > greedy delta, (c) the SOTA literature context.

### Minimum viable result (if Lean-in-the-loop is infeasible in time)
Still answers the question in weakened form, from checkpoints on CPU: train/val
loss curves + train/val exact-match gap (memorization check); exact-match@1,
contains-gold@k scaling (recall@k is a search-headroom proxy); parse-proxy validity.
Run `valid_tactic.py` **without** `--checker`.

## Scope traps to refuse

No HRM architecture changes (cycle tuning, halting, embedding tying, grad
accum/clipping in `pretrain.py`); no FA3-for-Ampere backport; no learned critic /
RL / GRPO / self-play / retrieval / whole-proof mode; **no live-Lean rollouts in
MCTS**; no vLLM/HF export; no PutnamBench/IMO; no attempt to match DeepSeek/ReProver
pass rates (evidence + analysis only).
