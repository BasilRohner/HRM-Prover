"""CPU test for the search stack (Gate: search harness correctness).

Part A — algorithm logic (ScriptedPolicy + StubChecker, no neural net, no Lean):
  a scripted policy ranks erroring "wrong" tactics above the single correct next
  tactic, so greedy (argmax) gets stuck while beam / best-first / MCTS must search
  past the distractors. Asserts greedy FAILS, the three search methods SOLVE, all
  stay within the model-call budget, and returned proofs are valid.

Part B — neural decoder (TacticPolicy over a tiny in-memory HRM):
  asserts propose() returns finite-logprob candidates, greedy (temp 0) is
  deterministic, and the reported sequence log-prob matches an independent
  teacher-forced recomputation.

Run (CPU): `HRM_ATTN=sdpa python scripts/test_search.py`
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from evaluation.search.checker import StubChecker
from evaluation.search.algorithms import SearchConfig, greedy, beam, best_first, mcts


class ScriptedPolicy:
    """For state 'goal[i/n]' returns erroring distractors ranked ABOVE the one
    correct tactic 't{i}', forcing search past greedy's argmax."""
    def propose(self, state_text, k=8, **kw):
        i = int(state_text.split("[")[1].split("/")[0])
        cands = [
            _C("wrong_a", -0.5), _C("wrong_b", -0.7),
            _C(f"t{i}", -1.2), _C("wrong_c", -2.0),
        ]
        return cands[:k]


class _C:
    def __init__(self, tactic, logprob):
        self.tactic = tactic
        self.logprob = logprob
        self.num_tokens = max(1, len(tactic))

    @property
    def norm_logprob(self):
        return self.logprob / self.num_tokens


def test_algorithms():
    checker = StubChecker(distractors=())   # wrong_* error (not distractors) -> greedy gets stuck
    theorem = ("t0", "t1", "t2")            # 3-step proof
    cfg = SearchConfig(k=4, beam_size=4, max_depth=8, num_sims=40, max_model_calls=64)
    pol = ScriptedPolicy()

    g = greedy(pol, checker, theorem, cfg)
    assert not g.solved, "greedy should get stuck on the top-ranked erroring tactic"
    print(f"  greedy : solved={g.solved} calls={g.model_calls} apps={g.tactic_apps} (expected fail)")

    for name, fn in (("beam", beam), ("best_first", best_first), ("mcts", mcts)):
        r = fn(pol, checker, theorem, cfg)
        assert r.solved, f"{name} should solve the 3-step theorem"
        assert list(r.proof) == list(theorem), f"{name} returned wrong proof: {r.proof}"
        assert r.model_calls <= cfg.max_model_calls, f"{name} exceeded budget"
        print(f"  {name:10}: solved={r.solved} proof={r.proof} calls={r.model_calls} apps={r.tactic_apps} nodes={r.nodes}")
    print("OK: greedy fails; beam/best_first/mcts solve within budget with correct proofs.")


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    specials = ["<|im_start|>", "<|im_end|>", "<|box_end|>", "<|object_ref_start|>"]
    words = ["intro", "simp", "rw", "exact", "h", "n", "goal", "x", "y", "0", "1", "<unk>"]
    vocab = {t: i for i, t in enumerate(specials + words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    info = {"boq": "<|im_start|>", "eoq": "<|im_end|>", "eoa": "<|box_end|>",
            "condition_mapping": {"direct": "<|object_ref_start|>"}}
    return tok, info, len(vocab)


def test_neural_decoder():
    from evaluation.search.policy import TacticPolicy
    from utils.functions import load_model_class
    from models.layers import find_multiple

    tok, info, raw_vocab = _tiny_tokenizer()
    vocab = find_multiple(raw_vocab, 256)
    cfg = {"max_seq_len": 64, "n_layers": 4, "hidden_size": 64, "num_heads": 4, "expansion": 4.0,
           "attn_type": "prefixlm", "init_type": "lecun_normal", "norm_type": "pre", "norm_eps": 1e-6,
           "pos_emb_type": "rope", "rope_theta": 10000.0, "half_layers": True, "H_cycles": 2, "L_cycles": 3,
           "H_override": {}, "bp_warmup_ratio": 0.0, "bp_min_steps": 2, "bp_max_steps": 5,
           "vocab_size": vocab, "target_only": True}
    torch.manual_seed(0)
    model = load_model_class("lm_head@LMHead")(
        load_model_class("baselines.hrm_nocarry_bp_warmup@HierarchicalReasoningModel")(cfg), cfg)

    pol = TacticPolicy(model, tok, info, device="cpu", max_prompt_len=64)

    # greedy determinism
    g1 = pol.propose("goal n h", k=1, temperature=0.0)
    g2 = pol.propose("goal n h", k=1, temperature=0.0)
    assert g1 and g2 and g1[0].tactic == g2[0].tactic, "greedy decode not deterministic"
    assert torch.isfinite(torch.tensor(g1[0].logprob)), "non-finite logprob"
    print(f"  greedy tactic={g1[0].tactic!r} logprob={g1[0].logprob:.3f} ntok={g1[0].num_tokens}")

    # sampled proposals: k candidates, finite logprobs, sorted desc
    cands = pol.propose("goal n h", k=6, temperature=1.0)
    assert len(cands) >= 1
    lps = [c.logprob for c in cands]
    assert all(torch.isfinite(torch.tensor(l)) for l in lps), "non-finite sampled logprob"
    assert lps == sorted(lps, reverse=True), "candidates not sorted by logprob desc"
    print(f"  sampled {len(cands)} unique candidates; top logprob={lps[0]:.3f}")

    # logprob correctness: teacher-force the EXACT generated ids (not a decode/re-encode
    # round-trip) — cross-validates the KV-cache decode path vs the varlen path.
    prompt = pol._encode_prompt("goal n h")
    ids, gen_lp = pol._generate(prompt, 1, 0.0, max_new_tokens=8)[0]
    manual = _teacher_forced_logprob(model, prompt, ids)
    assert abs(manual - gen_lp) < 1e-3, f"logprob mismatch: kvcache {gen_lp}, varlen {manual}"
    print(f"  logprob parity (kvcache vs varlen): {gen_lp:.4f} vs {manual:.4f} [ok]")
    print("OK: neural decoder deterministic, sorted, finite, and logprob-consistent.")


@torch.inference_mode()
def _teacher_forced_logprob(model, prompt_ids, gen_ids):
    """Independent recompute via the prefix-LM *varlen* path (cache=None): prompt as
    the bidirectional prefix, gen as the causal response — the exact semantics the
    incremental KV-cache decode reproduces. inputs = prompt + gen[:-1]; the logit
    predicting gen[t] sits at packed position P-1+t. Cross-validates that the
    varlen and KV-cache SDPA paths agree on token log-probs."""
    from smoke_forward import build_packed_batch
    P, L = len(prompt_ids), len(gen_ids)
    batch = build_packed_batch([(prompt_ids, gen_ids)], batch_max_length=P + L + 8)
    batch.pop("labels")  # want raw logits, not loss
    _, logits = model(carry=None, batch=batch)   # [T, vocab], no dist (labels absent)
    total = 0.0
    for t, tok_id in enumerate(gen_ids):
        lp = F.log_softmax(logits[P - 1 + t].float(), dim=-1)
        total += float(lp[tok_id])
    return total


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29560")
    print("[search] algorithm logic (ScriptedPolicy + StubChecker):")
    test_algorithms()
    print("[search] neural decoder (TacticPolicy + tiny HRM):")
    test_neural_decoder()
    print("PASS: search harness (4 algorithms + neural policy decoder) correct on CPU.")
