"""LeanInteract-backed proof-state checker (conforms to evaluation.search.checker.Checker).

Runs on CPU-only nodes (Lean needs no GPU). Uses the official Lean REPL via
LeanInteract: elaborate a theorem statement with `:= by sorry` to obtain a root
proof state, then apply tactics with ProofStep to branch to child states. Proof
states are session-local integer handles, so we key search nodes by tactic path
(the algorithms do), and re-elaborate each theorem in this server rather than
replaying states extracted by a different tool/version.

Install (cluster): `pip install lean-interact`, then a one-time mathlib cache via
`lake exe cache get` (minutes). Pin ONE Lean toolchain matching the miniF2F repo.

The import is guarded so this module loads on machines without lean_interact
(e.g. the local CPU box); construction then raises a clear error.
"""
from dataclasses import dataclass
from typing import Any, Optional

try:
    from lean_interact import AutoLeanServer, LeanREPLConfig, Command, ProofStep
    from lean_interact.interface import LeanError  # noqa: F401  (version-dependent)
    _HAS_LEAN = True
except Exception:  # pragma: no cover - exercised only where lean_interact is absent
    _HAS_LEAN = False


@dataclass
class LeanState:
    proof_state: int
    goals: str
    solved: bool = False


class LeanInteractChecker:
    """One warm Mathlib REPL. Create one per worker process (see run_search.py)."""

    def __init__(self, imports=("Mathlib",), lean_version: Optional[str] = None,
                 config: Any = None, tactic_timeout: Optional[int] = None):
        if not _HAS_LEAN:
            raise RuntimeError(
                "lean_interact is not installed. On the eval node: `pip install lean-interact`, "
                "then pin the Lean toolchain to the miniF2F version and `lake exe cache get`."
            )
        # A shared LeanREPLConfig may be passed in (recommended for multiprocessing:
        # build once, reuse across workers) or built here.
        if config is None:
            kwargs = {}
            if lean_version:
                kwargs["lean_version"] = lean_version
            config = LeanREPLConfig(**kwargs)
        self.config = config
        self.imports = "\n".join(f"import {m}" for m in imports)
        self.tactic_timeout = tactic_timeout
        self.server = AutoLeanServer(config)

    # ---- Checker protocol -------------------------------------------------------
    def root(self, theorem) -> Optional[LeanState]:
        """theorem: a formal statement string, e.g. '(n : Nat) : n + 0 = n', OR a full
        'theorem foo ... := by' header. We wrap it as `example <stmt> := by sorry` and
        take the resulting sorry's proof_state."""
        stmt = theorem["statement"] if isinstance(theorem, dict) else str(theorem)
        header = stmt if stmt.lstrip().startswith(("theorem", "example", "lemma")) else f"example {stmt}"
        if ":= by" not in header:
            header = header.rstrip() + " := by"
        cmd = f"{self.imports}\n{header}\n  sorry"
        resp = self.server.run(Command(cmd=cmd))
        sorries = getattr(resp, "sorries", None) or []
        if not sorries:
            return None  # statement did not elaborate / no open goal
        s = sorries[0]
        return LeanState(proof_state=s.proof_state, goals=_goals_text(s), solved=False)

    def step(self, state: LeanState, tactic: str):
        from evaluation.search.checker import StepResult
        try:
            resp = self.server.run(ProofStep(tactic=tactic, proof_state=state.proof_state))
        except Exception:
            return StepResult(ok=False, state=None, solved=False)
        if _has_error(resp):
            return StepResult(ok=False, state=None, solved=False)
        new_ps = getattr(resp, "proof_state", None)
        goals = getattr(resp, "goals", None)
        solved = (goals is not None and len(goals) == 0)
        child = LeanState(proof_state=new_ps if new_ps is not None else state.proof_state,
                          goals=_goals_text(resp), solved=solved)
        return StepResult(ok=True, state=child, solved=solved)

    def state_text(self, state: LeanState) -> str:
        return state.goals

    def verify_full(self, theorem, tactics) -> bool:
        """Re-check a found proof as a single whole-file command (guards against the
        REPL soundness edge cases in per-step checking)."""
        stmt = theorem["statement"] if isinstance(theorem, dict) else str(theorem)
        header = stmt if stmt.lstrip().startswith(("theorem", "example", "lemma")) else f"example {stmt}"
        if ":= by" not in header:
            header = header.rstrip() + " := by"
        body = "\n  ".join(tactics)
        cmd = f"{self.imports}\n{header}\n  {body}"
        resp = self.server.run(Command(cmd=cmd))
        return not _has_error(resp) and not (getattr(resp, "sorries", None) or [])


def _goals_text(resp_or_sorry) -> str:
    goals = getattr(resp_or_sorry, "goals", None)
    if goals is None:
        goals = getattr(resp_or_sorry, "goal", None)
    if isinstance(goals, (list, tuple)):
        return "\n\n".join(str(g) for g in goals)
    return str(goals) if goals is not None else ""


def _has_error(resp) -> bool:
    msgs = getattr(resp, "messages", None) or []
    for m in msgs:
        sev = getattr(m, "severity", None) or (m.get("severity") if isinstance(m, dict) else None)
        if sev == "error":
            return True
    # LeanError-typed responses
    return resp.__class__.__name__ == "LeanError" or bool(getattr(resp, "error", None))
