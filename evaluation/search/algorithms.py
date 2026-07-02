"""Step-level proof search: greedy, beam-8, best-first, and MCTS (PUCT).

All four share one node-expansion primitive (policy.propose -> checker.step over
the Lean-checker successor states) and a matched model-call budget, so the
greedy < beam < search comparison is apples-to-apples. Per the study design the
MCTS leaf value is the terminal checker reward plus a bounded policy-confidence
proxy — NO live-Lean rollouts and NO learned critic (the main cost risks).

The policy argument only needs `.propose(state_text, k, **kw) -> [cand]` where each
cand has `.tactic` (str) and `.logprob` (float). The checker needs `.root`,
`.step` (-> StepResult) and `.state_text`. This keeps search independent of both
the neural model and Lean (unit-tested with ScriptedPolicy + StubChecker).
"""
import heapq
import math
from dataclasses import dataclass, field


@dataclass
class SearchConfig:
    k: int = 8                    # top-k tactic expansion
    beam_size: int = 8
    max_depth: int = 10
    num_sims: int = 48            # MCTS simulations
    c_uct: float = 1.2
    max_model_calls: int = 64     # matched budget across methods
    temperature: float = 1.0
    max_new_tokens: int = 32
    length_normalized: bool = True  # best-first ranks by per-tactic mean logprob


@dataclass
class SearchResult:
    method: str
    solved: bool
    proof: list = field(default_factory=list)
    model_calls: int = 0
    tactic_apps: int = 0
    nodes: int = 0
    depth_reached: int = 0


def _expand(policy, checker, state, cfg):
    """Propose k tactics and apply each; return list of (tactic, child, solved, logprob).
    Counts as one model call; each successful apply is one tactic application."""
    cands = policy.propose(checker.state_text(state), k=cfg.k,
                           temperature=cfg.temperature, max_new_tokens=cfg.max_new_tokens)
    out, apps = [], 0
    for c in cands:
        r = checker.step(state, c.tactic)
        apps += 1
        if r.ok:
            out.append((c.tactic, r.state, r.solved, c.logprob))
    return out, apps


def greedy(policy, checker, theorem, cfg: SearchConfig) -> SearchResult:
    state = checker.root(theorem)
    proof, calls, apps = [], 0, 0
    for depth in range(cfg.max_depth):
        if calls >= cfg.max_model_calls:
            break
        cands = policy.propose(checker.state_text(state), k=1,
                               temperature=0.0, max_new_tokens=cfg.max_new_tokens)
        calls += 1
        if not cands:
            break
        r = checker.step(state, cands[0].tactic)
        apps += 1
        if not r.ok:
            break
        proof.append(cands[0].tactic)
        state = r.state
        if r.solved:
            return SearchResult("greedy", True, proof, calls, apps, len(proof), len(proof))
    return SearchResult("greedy", False, proof, calls, apps, 0, len(proof))


def beam(policy, checker, theorem, cfg: SearchConfig) -> SearchResult:
    beam_nodes = [(0.0, [checker.root(theorem)][0], [])]  # (cum_logprob, state, path)
    calls = apps = nodes = 0
    depth_reached = 0
    for depth in range(cfg.max_depth):
        depth_reached = depth
        children = []
        for cum, state, path in beam_nodes:
            if calls >= cfg.max_model_calls:
                break
            kids, a = _expand(policy, checker, state, cfg)
            calls += 1
            apps += a
            for tac, child, solved, lp in kids:
                nodes += 1
                npath = path + [tac]
                if solved:
                    return SearchResult("beam", True, npath, calls, apps, nodes, len(npath))
                children.append((cum + lp, child, npath))
        if not children:
            break
        children.sort(key=lambda x: x[0], reverse=True)
        beam_nodes = children[: cfg.beam_size]
        if calls >= cfg.max_model_calls:
            break
    return SearchResult("beam", False, [], calls, apps, nodes, depth_reached)


def best_first(policy, checker, theorem, cfg: SearchConfig) -> SearchResult:
    root = checker.root(theorem)
    # priority queue of (-score, tiebreak, cum_logprob, state, path)
    pq = [(-0.0, 0, 0.0, root, [])]
    tie = 1
    calls = apps = nodes = 0
    depth_reached = 0
    while pq and calls < cfg.max_model_calls:
        _, _, cum, state, path = heapq.heappop(pq)
        if len(path) >= cfg.max_depth:
            continue
        depth_reached = max(depth_reached, len(path))
        kids, a = _expand(policy, checker, state, cfg)
        calls += 1
        apps += a
        for tac, child, solved, lp in kids:
            nodes += 1
            npath = path + [tac]
            if solved:
                return SearchResult("best_first", True, npath, calls, apps, nodes, len(npath))
            ncum = cum + lp
            score = ncum / len(npath) if cfg.length_normalized else ncum
            heapq.heappush(pq, (-score, tie, ncum, child, npath))
            tie += 1
    return SearchResult("best_first", False, [], calls, apps, nodes, depth_reached)


class _MCTSNode:
    __slots__ = ("state", "path", "N", "W", "children", "priors", "child_state",
                 "child_solved", "expanded", "terminal")

    def __init__(self, state, path):
        self.state = state
        self.path = path
        self.N = 0
        self.W = 0.0
        self.children = {}       # tactic -> _MCTSNode
        self.priors = {}         # tactic -> prior prob
        self.child_state = {}    # tactic -> child state
        self.child_solved = {}   # tactic -> bool
        self.expanded = False
        self.terminal = False

    @property
    def Q(self):
        return self.W / self.N if self.N > 0 else 0.0


def mcts(policy, checker, theorem, cfg: SearchConfig) -> SearchResult:
    root = _MCTSNode(checker.root(theorem), [])
    calls = apps = nodes = 0
    depth_reached = 0

    def expand(node):
        nonlocal calls, apps, nodes
        kids, a = _expand(policy, checker, node.state, cfg)
        calls += 1
        apps += a
        if not kids:
            node.expanded = True
            return None, 0.0
        # priors = softmax over candidate logprobs
        lps = [lp for _, _, _, lp in kids]
        m = max(lps)
        exps = [math.exp(lp - m) for lp in lps]
        z = sum(exps)
        solved_path = None
        confs = []
        for (tac, child, solved, lp), e in zip(kids, exps):
            nodes += 1
            node.priors[tac] = e / z
            node.child_state[tac] = child
            node.child_solved[tac] = solved
            node.children[tac] = _MCTSNode(child, node.path + [tac])
            confs.append(e / z)
            if solved and solved_path is None:
                solved_path = node.path + [tac]
        node.expanded = True
        # leaf value: terminal reward if a solved child exists, else bounded
        # policy-confidence proxy (mean top prior). No live rollout.
        value = 1.0 if solved_path is not None else (max(confs) if confs else 0.0)
        return solved_path, value

    for _ in range(cfg.num_sims):
        if calls >= cfg.max_model_calls:
            break
        node = root
        trajectory = [node]
        # selection
        while node.expanded and node.children and len(node.path) < cfg.max_depth:
            sqrtN = math.sqrt(max(1, node.N))
            best_tac, best_score = None, -1e18
            for tac, child in node.children.items():
                u = cfg.c_uct * node.priors.get(tac, 0.0) * sqrtN / (1 + child.N)
                score = child.Q + u
                if score > best_score:
                    best_score, best_tac = score, tac
            if node.child_solved.get(best_tac):
                return SearchResult("mcts", True, node.path + [best_tac], calls, apps, nodes,
                                    len(node.path) + 1)
            node = node.children[best_tac]
            trajectory.append(node)
        depth_reached = max(depth_reached, len(node.path))
        # expansion / evaluation
        if len(node.path) >= cfg.max_depth:
            value = 0.0
        else:
            solved_path, value = expand(node)
            if solved_path is not None:
                return SearchResult("mcts", True, solved_path, calls, apps, nodes, len(solved_path))
        # backprop
        for n in trajectory:
            n.N += 1
            n.W += value

    return SearchResult("mcts", False, [], calls, apps, nodes, depth_reached)


ALGORITHMS = {"greedy": greedy, "beam": beam, "best_first": best_first, "mcts": mcts}
