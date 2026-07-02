"""Tactic policy over an HRM/Transformer checkpoint, for step-level proof search.

Given a pretty-printed proof state, proposes the top-K next tactics with sequence
log-probs (the priors beam / best-first / MCTS need). It reuses the model's own
KV-cache mechanism (`model.create_cache` + the head-wrapped forward), which runs
through whichever attention backend is active (SDPA on A100/CPU, FA3 on Hopper).

Decoding is plain eager (no torch.compile) so it runs and is testable on CPU with
a tiny in-memory model. The prompt framing matches training exactly
(`[boq][cond] state [eoq]` -> generate response tokens until `eoa`), so a model
trained via prepare_sft_data.py is decoded consistently.
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class TacticCandidate:
    tactic: str
    logprob: float          # summed token log-prob of the tactic (excl. eoa)
    num_tokens: int

    @property
    def norm_logprob(self) -> float:
        return self.logprob / max(1, self.num_tokens)


class TacticPolicy:
    def __init__(self, model, tokenizer, tokenizer_info, device="cpu",
                 condition="direct", max_prompt_len=512):
        self.model = model.eval()
        self.tok = tokenizer
        self.info = tokenizer_info
        self.device = torch.device(device)
        self.max_prompt_len = max_prompt_len

        def _id(name):
            tid = tokenizer.token_to_id(name)
            if tid is None:
                raise ValueError(f"special token {name!r} not in tokenizer")
            return tid

        cond_tok = tokenizer_info["condition_mapping"][condition]
        self.boq_id, self.eoq_id, self.eoa_id = _id(tokenizer_info["boq"]), _id(tokenizer_info["eoq"]), _id(tokenizer_info["eoa"])
        self.cond_id = _id(cond_tok)

    # ---- prompt / decode helpers ------------------------------------------------
    def _encode_prompt(self, state: str):
        state_ids = self.tok.encode(state).ids
        ids = [self.boq_id, self.cond_id, *state_ids, self.eoq_id]
        return ids[: self.max_prompt_len]

    def _decode_tactic(self, token_ids):
        if token_ids and token_ids[-1] == self.eoa_id:
            token_ids = token_ids[:-1]
        return self.tok.decode(token_ids).strip()

    # ---- core batched decoder ---------------------------------------------------
    @torch.inference_mode()
    def _generate(self, prompt_ids, num_samples, temperature, max_new_tokens):
        """Return list of (token_ids, summed_logprob) for `num_samples` continuations."""
        B = num_samples
        S = len(prompt_ids)
        max_len = S + max_new_tokens + 1
        cache = self.model.create_cache(max_batch_size=B, max_seq_len=max_len,
                                        dtype=torch.float32, device=self.device)

        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=self.device).unsqueeze(0).expand(B, S)
        pos = torch.arange(S, device=self.device).unsqueeze(0).expand(B, S)
        clen = torch.zeros(B, dtype=torch.int32, device=self.device)

        _, logits = self.model(carry=None, batch={
            "inputs": prompt, "position_ids": pos, "cache": cache, "cache_lengths": clen})
        clen = clen + S
        logits = logits[:, -1, :]  # [B, vocab]

        seqs = [[] for _ in range(B)]
        logps = torch.zeros(B, device=self.device)
        done = torch.zeros(B, dtype=torch.bool, device=self.device)

        for _ in range(max_new_tokens):
            logprobs = F.log_softmax(logits.float(), dim=-1)
            if temperature <= 1e-5:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(F.softmax(logits.float() / temperature, dim=-1), 1).squeeze(-1)
            step_lp = logprobs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)

            for b in range(B):
                if done[b]:
                    continue
                tid = int(nxt[b])
                seqs[b].append(tid)
                logps[b] += step_lp[b]
                if tid == self.eoa_id:
                    done[b] = True
            if bool(done.all()):
                break

            nxt_in = nxt.unsqueeze(-1)                                  # [B,1]
            pos_in = clen.long().unsqueeze(-1)                          # absolute positions
            _, logits = self.model(carry=None, batch={
                "inputs": nxt_in, "position_ids": pos_in, "cache": cache, "cache_lengths": clen})
            clen = clen + 1
            logits = logits[:, -1, :]

        return [(seqs[b], float(logps[b])) for b in range(B)]

    # ---- public API -------------------------------------------------------------
    def propose(self, state: str, k: int = 8, temperature: float = 1.0,
                max_new_tokens: int = 32) -> list[TacticCandidate]:
        """Top-k next-tactic candidates. Greedy (k==1 or temperature==0) returns the
        single argmax tactic; otherwise samples `k` continuations and dedups."""
        prompt = self._encode_prompt(state)
        if k == 1 or temperature <= 1e-5:
            gens = self._generate(prompt, 1, 0.0, max_new_tokens)
        else:
            gens = self._generate(prompt, k, temperature, max_new_tokens)

        best: dict[str, TacticCandidate] = {}
        for ids, lp in gens:
            tac = self._decode_tactic(ids)
            if not tac:
                continue
            cand = TacticCandidate(tactic=tac, logprob=lp, num_tokens=len(ids))
            if tac not in best or cand.logprob > best[tac].logprob:
                best[tac] = cand
        return sorted(best.values(), key=lambda c: c.logprob, reverse=True)[:k]

    # ---- construction from a trained checkpoint ---------------------------------
    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device="cuda", ckpt_epoch: Optional[int] = None,
                        ckpt_use_ema: bool = True, condition="direct"):
        from tokenizers import Tokenizer
        from simple_inference_engine import inference_load_checkpoint
        ckpt = inference_load_checkpoint(ckpt_path, ckpt_epoch, ckpt_use_ema, device=device)
        tok = Tokenizer.from_file(str(__import__("os").path.join(
            ckpt.tokenizer_info["tokenizer_path"], "tokenizer.json")))
        return cls(ckpt.model, tok, ckpt.tokenizer_info, device=device, condition=condition)
