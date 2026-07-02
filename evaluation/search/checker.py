"""Proof-state checker interface + a deterministic stub for CPU tests.

A `Checker` turns a theorem into a root proof state and applies tactics to states,
returning the child state and whether the proof is complete. The real backend is
`evaluation/lean/checker.py` (LeanInteract); `StubChecker` is a dependency-free
toy prover so the search algorithms can be unit-tested on CPU without Lean.
"""
from dataclasses import dataclass
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class StepResult:
    ok: bool                 # tactic applied without error
    state: Optional[Any]     # child proof state (None if error)
    solved: bool             # proof complete after this tactic


class Checker(Protocol):
    def root(self, theorem: Any) -> Any: ...
    def step(self, state: Any, tactic: str) -> StepResult: ...
    def state_text(self, state: Any) -> str: ...


class StubChecker:
    """Toy prover: a theorem is a list of tactics that solves it in order, applied
    from a state that counts how many correct-prefix tactics have been played.

    Any tactic equal to the next required tactic advances the state; the goal is
    solved when all required tactics are played. Any other tactic errors (ok=False)
    unless it is one of `distractors` (applies but does not progress). This gives
    the search a real signal: only the correct tactic sequence reaches `solved`.
    """
    def __init__(self, distractors=("simp", "ring")):
        self.distractors = set(distractors)

    def root(self, theorem):
        # theorem = tuple of required tactics; state = (theorem, progress index)
        return (tuple(theorem), 0)

    def state_text(self, state):
        required, i = state
        return f"goal[{i}/{len(required)}]"

    def step(self, state, tactic):
        required, i = state
        if i < len(required) and tactic == required[i]:
            j = i + 1
            return StepResult(ok=True, state=(required, j), solved=(j == len(required)))
        if tactic in self.distractors:
            return StepResult(ok=True, state=state, solved=False)  # applies, no progress
        return StepResult(ok=False, state=None, solved=False)
