#!/usr/bin/env bash
# Generic single-job SLURM wrapper (DISCO convention): wrap any command in one job,
# run under `uv run`. GPU is requested by default (training/eval need it); pass
# --cpu for a CPU-only job (e.g. data prep, Lean-only checks).
#
#   ./scripts/submit.sh torchrun --nproc_per_node=1 pretrain.py arch/size@arch=S data.path=data/sft ...
#   ./scripts/submit.sh --job-name=dataprep --cpu python scripts/build_lean_jsonl.py --out data/jsonl
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$PROJECT_DIR"
mkdir -p outputs/_jobs

JOB_NAME="hrm"; GRES="--gres=gpu:1"; TIME="24:00:00"; MEM="64G"; CPUS="8"
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --job-name=*) JOB_NAME="${1#--job-name=}";;
        --cpu)        GRES=""; MEM="32G"; CPUS="16";;
        --time=*)     TIME="${1#--time=}";;
        *) break;;
    esac
    shift
done

sbatch \
    --job-name="$JOB_NAME" \
    --output="outputs/_jobs/%x-%j.out" \
    --error="outputs/_jobs/%x-%j.err" \
    --chdir="$PROJECT_DIR" \
    --mem="$MEM" --cpus-per-task="$CPUS" --time="$TIME" $GRES \
    --account=disco-all \
    --partition=disco.all.scratch \
    --nodelist=tikgpu[06-09] \
    --export=NONE \
    --wrap "cd \"$PROJECT_DIR\"; export PATH=/usr/local/bin:/usr/bin:/bin:\${PATH:-}; export PATH=\$HOME/.local/bin:\$HOME/.cargo/bin:\$HOME/.elan/bin:\$PATH; set -a; [ -f .env ] && source .env; set +a; export PYTHONPATH=\"$PROJECT_DIR\"; export HRM_ATTN=\${HRM_ATTN:-sdpa}; export TMPDIR=\${TMPDIR:-\${SCRATCH:-/tmp}}; command -v uv >/dev/null || { echo 'ERROR: uv not on PATH'; exit 1; }; uv run $*"
