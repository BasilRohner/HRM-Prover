#!/usr/bin/env bash
# CPU smoke gate for the Lean-HRM feasibility harness. Runs every component that
# can be exercised without a GPU or Lean, in dependency order. All must pass
# before handing the job to the GPU cluster (Gates G1, G2, plus data/masking/
# multipack/search correctness).
#
# Usage (uv):  source scripts/nixos_local_env.sh   # NixOS lib shim + HRM_ATTN=sdpa
#              uv run --extra cpu bash scripts/run_cpu_smoke.sh
# (or activate any env where torch is importable and HRM_ATTN=sdpa is set.)
set -euo pipefail
cd "$(dirname "$0")/.."
export HRM_ATTN="${HRM_ATTN:-sdpa}"

echo "==================================================================="
echo " CPU SMOKE  (HRM_ATTN=$HRM_ATTN)"
echo "==================================================================="

run() { echo; echo ">>> $1"; shift; "$@"; }

run "G1: SDPA attention parity vs reference"        python scripts/test_sdpa_prefixlm.py
run "PrefixLM masking correctness"                  python scripts/test_masking.py
run "Multipack coverage / oversize guard"           python scripts/test_multipack_coverage.py
run "G2: full HRM path overfits (SDPA, no NaN)"     python scripts/smoke_forward.py
run "Search: 4 algorithms + neural decoder"         python scripts/test_search.py
run "Search driver wiring (selfcheck)"              python -m evaluation.search.run_search --selfcheck

# Data pipeline (offline synthetic): build -> tokenizer -> prepare -> V1Dataset
SMOKE_DIR="${TMPDIR:-/tmp}/hrm_lean_smoke"
rm -rf "$SMOKE_DIR"; mkdir -p "$SMOKE_DIR"
run "Data: build synthetic JSONL"    python scripts/build_lean_jsonl.py --out "$SMOKE_DIR/jsonl" --synthetic 300 --val-size 30
run "Data: train Lean BPE tokenizer" python scripts/train_lean_tokenizer.py --corpus "$SMOKE_DIR/jsonl/train.jsonl" --vocab 2000 --out "$SMOKE_DIR/tok/tokenizer.json"
run "Data: prepare_sft_data"         python scripts/prepare_sft_data.py --train "$SMOKE_DIR/jsonl/train.jsonl" --tokenizer "$SMOKE_DIR/tok/tokenizer.json" --output "$SMOKE_DIR/sft" --epochs 2 --context-size 513
run "Data: empty-response filter"    env TOKENIZER="$SMOKE_DIR/tok/tokenizer.json" python scripts/test_prepare_sft_filter.py
rm -rf "$SMOKE_DIR"

echo
echo "==================================================================="
echo " ALL CPU SMOKE CHECKS PASSED — ready for cluster handoff."
echo "==================================================================="
