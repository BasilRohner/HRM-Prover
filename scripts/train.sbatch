#!/usr/bin/env bash
# From-scratch training on the ETH ITET / DISCO partition as a SLURM ARRAY over the
# two architectures: HRM (task 0) and the size-matched vanilla-transformer control
# (task 1). One A100 per task. Runtime is uv (`uv run torchrun ...`); pyproject.toml
# defines the env. Mirrors the DISCO sbatch convention (.env sourcing, PYTHONPATH,
# --account/--partition/--nodelist, outputs/_jobs/%x-%A_%a.out).
#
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
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
while [ "$PROJECT_DIR" != "/" ] && [ ! -f "$PROJECT_DIR/pretrain.py" ]; do
    PROJECT_DIR="$(dirname "$PROJECT_DIR")"
done
[ -f "$PROJECT_DIR/pretrain.py" ] || { echo "repo root (pretrain.py) not found" >&2; exit 1; }
cd "$PROJECT_DIR"
mkdir -p outputs/_jobs
set -a; [ -f .env ] && source .env; set +a
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export HRM_ATTN="${HRM_ATTN:-sdpa}"        # A100 = Ampere -> SDPA backend
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

ARCHS=(hrm transformer)
ARCH=${ARCHS[${SLURM_ARRAY_TASK_ID:-0}]}
EPOCHS=${EPOCHS:-6}
GBS=${GBS:-8192}
DATA=${LEAN_DATA_DIR:-data}/sft
CKPT=${CHECKPOINT_DIR:-checkpoints}/lean_${ARCH}_S

echo "task ${SLURM_ARRAY_TASK_ID:-0}  arch=$ARCH  epochs=$EPOCHS  gbs=$GBS  host=$(hostname)"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-hrm-vs-transformer-control}"
export WANDB_NAME="${ARCH}-S-lean"

uv run torchrun --nproc_per_node=1 pretrain.py \
    arch/net@arch="$ARCH" arch/size@arch=S data.path="$DATA" \
    epochs="$EPOCHS" global_batch_size="$GBS" lr=3e-4 lr_min_ratio=0.1 lr_warmup_steps=750 \
    ema=0.999 +checkpoint_path="$CKPT"

echo "== task ${SLURM_ARRAY_TASK_ID:-0} DONE -> $CKPT =="
