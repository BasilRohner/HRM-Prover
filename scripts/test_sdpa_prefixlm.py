"""Gate G1: correctness of the SDPA attention backend vs an independent reference.

The reference re-derives the PrefixLM two-pass semantics that FlashAttention-3
implements (bidirectional over the prefix region, causal over the response region)
with explicit fp32 masked-softmax — NOT by reusing the backend's own mask builder —
so a bug in `_build_prefixlm_mask` cannot hide.

Run (CPU): `HRM_ATTN=sdpa python scripts/test_sdpa_prefixlm.py`
Passes if max abs diff < 1e-5 on randomized packed batches (incl. single-token
responses and padding) and the KV-cache path matches a full-sequence reference.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from models.flash_attention_prefixlm_v2 import compute_aux_seq_tensors_scalars
from models.attention_backends import sdpa_varlen_prefixlm, sdpa_with_kvcache

TOL = 1e-5


def _naive_prefixlm(q, k, v, prefix_lens, causal_lens, is_causal):
    """Independent reference: emulate FA3's two passes with explicit softmax.

    q,k,v: [T, H, D] (fp32). Returns [T, H, D] with padded rows = 0.
    """
    T, H, D = q.shape
    out = torch.zeros_like(q)
    scale = 1.0 / (D ** 0.5)
    pos = 0
    for p, c in zip(prefix_lens, causal_lens):
        L = int(p) + int(c)
        if L == 0:
            continue
        seg = slice(pos, pos + L)
        qs, ks, vs = q[seg], k[seg], v[seg]          # [L,H,D]
        scores = torch.einsum("ihd,jhd->hij", qs, ks) * scale  # [H,L,L]
        li = torch.arange(L)
        i = li[:, None]
        j = li[None, :]
        prefix_q = i < int(p)
        if is_causal:
            prefix_allow = (j < int(p)) & (j <= i)
        else:
            prefix_allow = j < int(p)
        response_allow = j <= i
        allow = torch.where(prefix_q, prefix_allow, response_allow)  # [L,L]
        neg = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~allow[None], neg)
        attn = torch.softmax(scores, dim=-1)                         # [H,L,L]
        out[seg] = torch.einsum("hij,jhd->ihd", attn, vs)
        pos += L
    return out


def _make_batch(seg_specs, H, D, pad, seed):
    """seg_specs: list of (prefix_len, causal_len). Returns q,k,v + metadata."""
    g = torch.Generator().manual_seed(seed)
    prefix_lens = np.array([p for p, _ in seg_specs], dtype=np.int32)
    causal_lens = np.array([c for _, c in seg_specs], dtype=np.int32)
    total = int((prefix_lens + causal_lens).sum())
    T = total + pad
    q = torch.randn(T, H, D, generator=g)
    k = torch.randn(T, H, D, generator=g)
    v = torch.randn(T, H, D, generator=g)
    tensors, scalars = compute_aux_seq_tensors_scalars(prefix_lens, causal_lens, T)
    meta = dict(
        prefix_lens=torch.from_numpy(tensors["prefix_lens"]),
        causal_lens=torch.from_numpy(tensors["causal_lens"]),
        cu_seqlens=torch.from_numpy(tensors["cu_seqlens"]),
        total_seqlen=torch.tensor(scalars["total_seqlen"]),
        numseqs=torch.tensor(scalars["numseqs"]),
        max_seqlen_prefix=torch.tensor(scalars["max_seqlen_prefix"]),
        max_seqlen_causal=torch.tensor(scalars["max_seqlen_causal"]),
        max_seqlen_all=torch.tensor(scalars["max_seqlen_all"]),
    )
    return q, k, v, prefix_lens, causal_lens, total, meta


def test_varlen():
    cases = [
        ([(5, 3)], 0),
        ([(5, 3), (4, 6)], 0),
        ([(7, 1), (2, 1), (3, 4)], 5),      # single-token responses + padding
        ([(1, 1)], 3),                       # minimal segment + padding
        ([(8, 8), (2, 9), (6, 2), (1, 5)], 7),
    ]
    worst = 0.0
    for is_causal in (False, True):
        for si, (specs, pad) in enumerate(cases):
            q, k, v, pl, cl, total, meta = _make_batch(specs, H=4, D=16, pad=pad, seed=100 + si)
            ref = _naive_prefixlm(q, k, v, pl, cl, is_causal)
            got = sdpa_varlen_prefixlm(q, k, v, is_causal, **meta)
            diff = (ref[:total] - got[:total]).abs().max().item()
            pad_ok = got[total:].abs().max().item() if got.shape[0] > total else 0.0
            worst = max(worst, diff, pad_ok)
            status = "ok" if (diff < TOL and pad_ok < TOL) else "FAIL"
            print(f"  varlen is_causal={is_causal} case{si} specs={specs} pad={pad}: "
                  f"maxdiff={diff:.2e} pad={pad_ok:.2e} [{status}]")
            assert diff < TOL, f"varlen mismatch {diff}"
            assert pad_ok < TOL, f"padded rows not zeroed {pad_ok}"
    print(f"  varlen worst abs diff = {worst:.2e}")


def test_kvcache():
    """Prefill a prompt then decode; compare each step to a full non-causal SDPA
    over the same accumulated keys (PrefixLM decode uses causal=False)."""
    B, H, D, max_seq = 2, 4, 16, 32
    g = torch.Generator().manual_seed(7)
    kc = torch.zeros(B, max_seq, H, D)
    vc = torch.zeros(B, max_seq, H, D)
    cache_seqlens = torch.zeros(B, dtype=torch.int32)

    prompt_len = 5
    qp = torch.randn(B, prompt_len, H, D, generator=g)
    kp = torch.randn(B, prompt_len, H, D, generator=g)
    vp = torch.randn(B, prompt_len, H, D, generator=g)
    _ = sdpa_with_kvcache(qp, kp, vp, kc, vc, cache_seqlens, causal=False)
    cache_seqlens += prompt_len

    k_all = [kp.clone()]
    v_all = [vp.clone()]
    worst = 0.0
    for step in range(4):
        qd = torch.randn(B, 1, H, D, generator=g)
        kd = torch.randn(B, 1, H, D, generator=g)
        vd = torch.randn(B, 1, H, D, generator=g)
        got = sdpa_with_kvcache(qd, kd, vd, kc, vc, cache_seqlens, causal=False)  # [B,1,H,D]
        k_all.append(kd.clone())
        v_all.append(vd.clone())
        cache_seqlens += 1
        # reference: attend qd over all accumulated keys (non-causal)
        K = torch.cat(k_all, dim=1)
        V = torch.cat(v_all, dim=1)
        scale = 1.0 / (D ** 0.5)
        scores = torch.einsum("bihd,bjhd->bhij", qd.float(), K.float()) * scale
        attn = torch.softmax(scores, dim=-1)
        ref = torch.einsum("bhij,bjhd->bihd", attn, V.float())
        diff = (ref - got.float()).abs().max().item()
        worst = max(worst, diff)
        status = "ok" if diff < TOL else "FAIL"
        print(f"  kvcache decode step {step}: maxdiff={diff:.2e} [{status}]")
        assert diff < TOL, f"kvcache mismatch {diff}"
    print(f"  kvcache worst abs diff = {worst:.2e}")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("[G1] SDPA varlen PrefixLM parity:")
    test_varlen()
    print("[G1] SDPA KV-cache parity:")
    test_kvcache()
    print("G1 PASS: SDPA backend matches reference within tol", TOL)
