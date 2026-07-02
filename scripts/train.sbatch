#!/usr/bin/env bash
# From-scratch training on the ETH ITET / DISCO partition as a SLURM ARRAY over the
# two architectures: HRM (task 0) and the size-matched vanilla-transformer control
# (task 1). One A100 per task. Runtime is uv (`uv run torchrun ...`). Structure
# mirrors the proven DISCO Coverage-MCTS proofnet.sbatch (clean env + uv + auto-setup).
#
# Prereq (once, login node with network):  bash scripts/setup_cluster.sh
# Submit from the repo root:
#   sbatch scripts/train.sbatch
#   EPOCHS=8 GBS=8192 sbatch scripts/train.sbatch
#
#SBATCH --job-name=hrm-lean-train
#SBATCH --output=outputs/_jobs/%x-%A_%a.out
#SBATCH --error=outputs/_jobs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --account=disco-all
#SBATCH --partition=disco.all.scratch
#SBATCH --nodelist=tikgpu[06-09]
#SBATCH --export=NONE
# --export=NONE runs the job in a CLEAN env: a conda/venv active in the submit shell
# otherwise leaks PYTHONHOME/PYTHONPATH/LD_LIBRARY_PATH and fails the ITET TaskProlog.
# The job re-derives PATH/.env/uv below, so a clean env is safe.
set -euo pipefail
# Robust repo-root resolution (SLURM spools the script elsewhere; $BASH_SOURCE is unreliable).
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
while [ "$PROJECT_DIR" != "/" ] && [ ! -f "$PROJECT_DIR/pretrain.py" ]; do
    PROJECT_DIR="$(dirname "$PROJECT_DIR")"
done
[ -f "$PROJECT_DIR/pretrain.py" ] || { echo "ERROR: repo root (pretrain.py) not found from ${SLURM_SUBMIT_DIR:-$PWD}" >&2; exit 1; }
cd "$PROJECT_DIR"
mkdir -p outputs/_jobs checkpoints

# Under --export=NONE the env is minimal: rebuild PATH and locate user-installed uv.
export PATH="/usr/local/bin:/usr/bin:/bin:${PATH:-}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:${PATH}"
set -a; [ -f .env ] && source .env; set +a
export PYTHONPATH="$PROJECT_DIR"
export TMPDIR="${TMPDIR:-${SCRATCH:-/tmp}}"
export HRM_ATTN="${HRM_ATTN:-sdpa}"                 # A100 = Ampere -> SDPA backend
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
command -v uv >/dev/null || { echo "ERROR: 'uv' not on PATH under --export=NONE. Add its dir (e.g. \$HOME/.local/bin) to .env" >&2; exit 1; }
# W&B: fall back to offline if no API key, so wandb.init never blocks on a network-less node.
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_MODE="${WANDB_MODE:-offline}"

# Auto-provision the uv env on first run so a bare `sbatch` works. Guard on torch
# being importable (not just .venv existing) — a bare `uv run` for data prep may have
# built a torch-less core env. Needs network on the node; else run setup on a login node.
if ! uv run --no-sync python -c "import torch" >/dev/null 2>&1; then
    echo "== torch not in env -> uv sync --extra gpu (first run only) =="
    uv sync --extra gpu || { echo "ERROR: uv sync failed. Run 'bash scripts/setup_cluster.sh' on a login node (needs network)." >&2; exit 1; }
fi

ARCHS=(hrm transformer)
ARCH=${ARCHS[${SLURM_ARRAY_TASK_ID:-0}]}
EPOCHS=${EPOCHS:-6}
GBS=${GBS:-8192}
DATA="${LEAN_DATA_DIR:-data}/sft"
CKPT="${CHECKPOINT_DIR:-checkpoints}/lean_${ARCH}_S"
[ -d "$DATA" ] || { echo "ERROR: training data not found at $DATA. Run the data-prep steps (README §2) first." >&2; exit 1; }
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-hrm-vs-transformer-control}"

echo "task ${SLURM_ARRAY_TASK_ID:-0}  arch=$ARCH  epochs=$EPOCHS  gbs=$GBS  data=$DATA  host=$(hostname)"

# project_name/run_name must be APPENDED (+) — they are not in cfg_pretrain.yaml.
uv run torchrun --nproc_per_node=1 pretrain.py \
    arch/net@arch="$ARCH" arch/size@arch=S data.path="$DATA" \
    epochs="$EPOCHS" global_batch_size="$GBS" lr=3e-4 lr_min_ratio=0.1 lr_warmup_steps=750 \
    ema=0.999 +checkpoint_path="$CKPT" \
    +project_name="${WANDB_PROJECT:-hrm-lean-prover}" +run_name="${ARCH}-S-lean"

echo "== task ${SLURM_ARRAY_TASK_ID:-0} DONE -> $CKPT =="
