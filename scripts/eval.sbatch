#!/usr/bin/env bash
# Evaluate a trained checkpoint: offline val loss, tactic quality + Lean valid-tactic
# rate, and the greedy/beam/best-first/MCTS search comparison on the miniF2F holdout.
# Needs a GPU (policy generation) + CPUs + Lean (checker). Structure mirrors the proven
# DISCO Coverage-MCTS proofnet.sbatch (clean env + uv + elan/Lean + auto-setup).
#
# Prereq (once, login node): bash scripts/setup_cluster.sh   (builds uv env + Lean + Mathlib)
# Submit:
#   ARCH=hrm sbatch scripts/eval.sbatch
#   ARCH=transformer sbatch scripts/eval.sbatch
#
#SBATCH --job-name=hrm-lean-eval
#SBATCH --output=outputs/_jobs/%x-%j.out
#SBATCH --error=outputs/_jobs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --account=disco-all
#SBATCH --partition=disco.all.scratch
#SBATCH --nodelist=tikgpu[06-09]
#SBATCH --export=NONE
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
while [ "$PROJECT_DIR" != "/" ] && [ ! -f "$PROJECT_DIR/pretrain.py" ]; do
    PROJECT_DIR="$(dirname "$PROJECT_DIR")"
done
[ -f "$PROJECT_DIR/pretrain.py" ] || { echo "ERROR: repo root (pretrain.py) not found" >&2; exit 1; }
cd "$PROJECT_DIR"
mkdir -p outputs/_jobs results

export PATH="/usr/local/bin:/usr/bin:/bin:${PATH:-}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:${PATH}"
set -a; [ -f .env ] && source .env; set +a
export PYTHONPATH="$PROJECT_DIR"
export PATH="$HOME/.elan/bin:${PATH}"               # user-space Lean (setup_cluster.sh)
export TMPDIR="${TMPDIR:-${SCRATCH:-/tmp}}"
export HRM_ATTN="${HRM_ATTN:-sdpa}"
command -v uv >/dev/null || { echo "ERROR: 'uv' not on PATH under --export=NONE. Add its dir to .env" >&2; exit 1; }
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_MODE="${WANDB_MODE:-offline}"

ARCH=${ARCH:-hrm}
CKPT="${CHECKPOINT_DIR:-checkpoints}/lean_${ARCH}_S"
DATA="${LEAN_DATA_DIR:-data}"
HOLDOUT="${HOLDOUT:-/minif2f/test.jsonl}"
LEAN_VERSION="${LEAN_VERSION:-v4.9.0}"

# Auto-provision uv env + Lean on first run (guard on the actual imports/binaries, not
# just dir existence). Needs network on the node; else run setup once on a login node.
if ! uv run --no-sync python -c "import torch, lean_interact" >/dev/null 2>&1 || [ ! -x "$HOME/.elan/bin/elan" ]; then
    echo "== env or Lean missing -> running scripts/setup_cluster.sh (first run only) =="
    bash scripts/setup_cluster.sh || { echo "ERROR: setup failed. Run 'bash scripts/setup_cluster.sh' on a login node (needs network)." >&2; exit 1; }
    export PATH="$HOME/.elan/bin:${PATH}"
fi
[ -d "$CKPT" ] || { echo "ERROR: checkpoint not found at $CKPT. Train first (scripts/train.sbatch)." >&2; exit 1; }
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-hrm-vs-transformer-control}"

echo "eval arch=$ARCH  ckpt=$CKPT  holdout=$HOLDOUT  host=$(hostname)"

echo "== [1/3] offline val loss =="
uv run python scripts/eval_val_loss.py --ckpt "$CKPT" --val-data "$DATA/val" --device cuda \
    --wandb --arch "$ARCH"

echo "== [2/3] offline tactic quality (exact@1, contains-gold@k, parse proxy) =="
# ntp val rows are (state, gold tactic) with no theorem statement, so the real Lean
# valid-tactic-rate can't be computed here (F5); the Lean-in-the-loop signal comes
# from the search step below on miniF2F (which has statements). Offline metrics only:
uv run python -m evaluation.lean.valid_tactic --ckpt "$CKPT" \
    --val "$DATA/jsonl_tf/val.jsonl" --k 8 --device cuda

echo "== [3/3] greedy / beam / best-first / MCTS on holdout =="
uv run python -m evaluation.search.run_search --ckpt "$CKPT" \
    --holdout "$HOLDOUT" --max-theorems 200 --lean-version "$LEAN_VERSION" \
    --out "results/results_${ARCH}.json" --wandb --arch "$ARCH"

echo "== eval DONE -> results/results_${ARCH}.json =="
