#!/usr/bin/env bash
# Evaluate a trained checkpoint: offline val loss, tactic quality + Lean valid-tactic
# rate, and the greedy/beam/best-first/MCTS search comparison on the miniF2F holdout.
# Needs a GPU (policy generation) + CPUs (Lean checker workers). Run after training.
#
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
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
while [ "$PROJECT_DIR" != "/" ] && [ ! -f "$PROJECT_DIR/pretrain.py" ]; do
    PROJECT_DIR="$(dirname "$PROJECT_DIR")"
done
cd "$PROJECT_DIR"; mkdir -p outputs/_jobs results
set -a; [ -f .env ] && source .env; set +a
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HRM_ATTN="${HRM_ATTN:-sdpa}"

ARCH=${ARCH:-hrm}
CKPT=${CHECKPOINT_DIR:-checkpoints}/lean_${ARCH}_S
DATA=${LEAN_DATA_DIR:-data}
HOLDOUT=${HOLDOUT:-/minif2f/test.jsonl}
LEAN_VERSION=${LEAN_VERSION:-v4.9.0}

echo "eval arch=$ARCH ckpt=$CKPT host=$(hostname)"

echo "== [1/3] offline val loss =="
uv run python scripts/eval_val_loss.py --ckpt "$CKPT" --val-data "$DATA/val" --device cuda

echo "== [2/3] tactic quality + Lean valid-tactic rate =="
uv run python -m evaluation.lean.valid_tactic --ckpt "$CKPT" \
    --val "$DATA/jsonl_tf/val.jsonl" --k 8 --device cuda --checker --lean-version "$LEAN_VERSION"

echo "== [3/3] greedy / beam / best-first / MCTS on holdout =="
uv run python -m evaluation.search.run_search --ckpt "$CKPT" \
    --holdout "$HOLDOUT" --max-theorems 200 --lean-version "$LEAN_VERSION" \
    --out "results/results_${ARCH}.json"

echo "== eval DONE -> results/results_${ARCH}.json =="
