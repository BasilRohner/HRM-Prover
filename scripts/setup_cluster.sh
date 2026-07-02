#!/usr/bin/env bash
# One-time cluster setup (ETH ITET / DISCO). No Docker, no root: everything installs
# in user space on a LOGIN node with outbound network. Mirrors the DISCO Coverage-MCTS
# convention: uv builds the Python env from pyproject.toml; elan installs the Lean
# toolchain; LeanInteract builds its REPL + fetches prebuilt Mathlib oleans (no
# from-source compile). Compute nodes then reuse it via PATH (.env).
#
#   bash scripts/setup_cluster.sh              # GPU env (training + eval policy)
#   SKIP_LEAN=1 bash scripts/setup_cluster.sh  # env only, skip the Lean/elan step
#
# Idempotent. Run from the repo root on a LOGIN node.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
mkdir -p outputs/_jobs results checkpoints    # SLURM --output dirs must exist before sbatch
set -a; [ -f .env ] && source .env; set +a
LEAN_VERSION="${LEAN_VERSION:-v4.9.0}"   # MUST match the miniF2F repo toolchain

echo "== [1/4] uv env (--extra gpu --extra lean --extra dev) =="
uv sync --extra gpu --extra lean --extra dev

echo "== [2/4] CUDA torch sanity =="
uv run python -c "import torch; print('  torch', torch.__version__, 'cuda_build', torch.version.cuda, 'is_available', torch.cuda.is_available())" || true

if [ "${SKIP_LEAN:-0}" = "1" ]; then
    echo "== [3/4] SKIP_LEAN=1 -> skipping elan/Lean setup =="
else
    echo "== [3/4] elan + Lean toolchain $LEAN_VERSION (user space; cluster has no Lean) =="
    if [ ! -x "$HOME/.elan/bin/elan" ]; then
        curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            | sh -s -- -y --default-toolchain none
    fi
    export PATH="$HOME/.elan/bin:$PATH"
    elan toolchain install "leanprover/lean4:$LEAN_VERSION"

    echo "== [4/4] LeanInteract warmup: build REPL + fetch prebuilt Mathlib for $LEAN_VERSION =="
    # LeanREPLConfig(lean_version=..) clones/builds leanprover-community/repl and, with
    # a Mathlib project, runs `lake exe cache get` (prebuilt oleans, minutes). This is
    # the LeanInteract equivalent of the raw repl setup; exact kwargs are version-
    # dependent, so adjust if your lean-interact release differs.
    if ! uv run python - "$LEAN_VERSION" <<'PY'
import sys
from lean_interact import LeanREPLConfig
try:
    from lean_interact import LeanServer, Command
except Exception:
    LeanServer = Command = None
ver = sys.argv[1]
cfg = LeanREPLConfig(lean_version=ver)  # builds REPL; add project=... for Mathlib per your version
print("  LeanREPLConfig ready for", ver)
if LeanServer and Command:
    s = LeanServer(cfg)
    r = s.run(Command(cmd="theorem _t (n : Nat) : n + 0 = n := by simp"))
    print("  trivial theorem check:", "OK" if not getattr(r, "messages", None) else r)
PY
    then
        echo "  WARN: LeanInteract warmup failed. Check lean-interact version / elan PATH."
        echo "        Ensure \$HOME/.elan/bin is on PATH in .env, then re-run."
    fi
fi

cat <<EOF

== DONE ==
Add elan (+ any repl bin) to PATH in .env so the sbatch jobs see it:
  echo 'PATH=\$HOME/.elan/bin:\$PATH' >> .env
Then submit:
  sbatch scripts/train.sbatch          # HRM + transformer control (array 0-1)
  sbatch scripts/eval.sbatch           # after training completes
EOF
