"""Portable attention backends for HRM-Text.

The default training/inference path uses FlashAttention-3 (`models/layers.py`,
`models/flash_attention_prefixlm_v2.py`), which is **Hopper-only** (sm90). This
module provides a `torch.nn.functional.scaled_dot_product_attention` (SDPA)
fallback that runs on:

  * A100 / Ampere (sm80) and any other CUDA GPU, and
  * CPU (for local smoke tests, where no CUDA / FA3 is available).

It reproduces the exact math of the FA3 two-pass PrefixLM path:
  * a **bidirectional** pass over each sample's prefix (instruction) region, and
  * a **causal** pass over each sample's response region (attending to the whole
    sample, prefix + response-so-far).

Selection is via the `HRM_ATTN` env var (see `models/layers.py`):
`HRM_ATTN=sdpa` uses this module; anything else keeps FA3.

Memory note: the varlen path materializes a dense ``[T, T]`` additive mask over
the packed sequence (T = per-step packed token budget). This is O(T^2) memory, so
on GPU keep the packed length (`global_batch_size`) modest; the throughput/VRAM
gate (G3) measures this before committing the full run. Correctness — not GPU
memory — is this module's job; it is the parity oracle for the FA3 path.
"""
from typing import Optional

import torch
from torch import Tensor
import torch.nn.functional as F


NEG_INF = float("-inf")


def _build_prefixlm_mask(
    T: int,
    is_causal: bool,
    prefix_lens: Tensor,
    causal_lens: Tensor,
    cu_seqlens: Tensor,
    total_seqlen: int,
    numseqs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Dense additive PrefixLM attention mask of shape ``[T, T]``.

    ``0.0`` where attention is allowed, ``-inf`` where blocked. Built from the
    packed segment metadata (same tensors FA3 consumes). Padded rows/cols
    (index >= ``total_seqlen``) are fully blocked except the diagonal, so their
    softmax does not produce NaNs; their outputs are zeroed by the caller to
    mirror the FA3 `out[total_seqlen:] = 0` behaviour.

    allowed(i, j) for query i, key j in the same segment (local indices, prefix
    region ``[0, p)``, response region ``[p, L)``):
      * prefix query  (i < p): j < p          (bidirectional over prefix)
                               and j <= i if `is_causal` (causal-prefix variant)
      * response query (i >= p): j <= i        (causal over prefix + response)
    Cross-segment attention is always blocked.
    """
    mask = torch.full((T, T), NEG_INF, device=device, dtype=dtype)

    prefix_lens = prefix_lens.tolist()
    causal_lens = causal_lens.tolist()
    cu = cu_seqlens.tolist()

    for s in range(numseqs):
        start = cu[s]
        p = prefix_lens[s]
        c = causal_lens[s]
        L = p + c
        if L <= 0:
            continue

        idx = torch.arange(L, device=device)
        i = idx[:, None]
        j = idx[None, :]

        prefix_q = i < p
        if is_causal:
            prefix_allow = (j < p) & (j <= i)
        else:
            prefix_allow = j < p
        response_allow = j <= i
        allow = torch.where(prefix_q, prefix_allow, response_allow)

        block = torch.where(
            allow,
            torch.zeros((), device=device, dtype=dtype),
            torch.full((), NEG_INF, device=device, dtype=dtype),
        )
        mask[start : start + L, start : start + L] = block

    # Padded rows (beyond the real packed tokens) self-attend to avoid all -inf
    # softmax rows; their outputs are zeroed by the caller regardless.
    if total_seqlen < T:
        diag = torch.arange(total_seqlen, T, device=device)
        mask[diag, diag] = 0.0

    return mask


def sdpa_varlen_prefixlm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    is_causal: bool,
    # CUDA/CPU tensors
    prefix_lens: Tensor,
    causal_lens: Tensor,
    cu_seqlens: Tensor,
    # scalar tensors (CPU in the real pipeline)
    total_seqlen: Tensor,
    numseqs: Tensor,
    max_seqlen_prefix: Tensor,
    max_seqlen_causal: Tensor,
    max_seqlen_all: Tensor,
) -> Tensor:
    """SDPA equivalent of `flash_attn_varlen_prefixlm` (training path).

    q, k, v: ``[T, num_heads, head_dim]`` packed (no batch dim), matching the
    FA3 call site in `models/layers.py`. Returns ``[T, num_heads, head_dim]``.
    """
    T, num_heads, head_dim = q.shape
    total = int(total_seqlen.item())
    nseq = int(numseqs.item())

    mask = _build_prefixlm_mask(
        T, is_causal, prefix_lens, causal_lens, cu_seqlens,
        total, nseq, device=q.device, dtype=torch.float32,
    )

    # [T, H, D] -> [1, H, T, D]
    q_ = q.permute(1, 0, 2).unsqueeze(0).to(torch.float32)
    k_ = k.permute(1, 0, 2).unsqueeze(0).to(torch.float32)
    v_ = v.permute(1, 0, 2).unsqueeze(0).to(torch.float32)

    out = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask.unsqueeze(0).unsqueeze(0))
    # [1, H, T, D] -> [T, H, D]
    out = out.squeeze(0).permute(1, 0, 2).to(q.dtype)

    # Zero padded rows, mirroring FA3 `out[total_seqlen:] = 0`.
    if total < T:
        out = out.clone()
        out[total:] = 0
    return out


def sdpa_with_kvcache(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cache_seqlens: Tensor,
    causal: bool,
) -> Tensor:
    """SDPA equivalent of `flash_attn_with_kvcache` (decode/prefill path).

    Writes new k/v into the static cache at ``cache_seqlens`` (per batch element),
    then attends q over the valid cached range ``[0, cache_seqlens + S)``.

    q, k, v:            ``[B, S, num_heads, head_dim]`` (S = prompt len for prefill, 1 for decode)
    k_cache, v_cache:   ``[B, max_seq_len, num_heads, head_dim]`` (mutated in place)
    cache_seqlens:      ``[B]`` int, current filled length per element
    Returns:            ``[B, S, num_heads, head_dim]``
    """
    B, S, num_heads, head_dim = q.shape
    max_seq_len = k_cache.shape[1]

    # Write new k/v into the cache at [cache_seqlens, cache_seqlens + S) per element.
    pos = cache_seqlens.view(B, 1) + torch.arange(S, device=q.device).view(1, S)  # [B, S]
    idx = pos.view(B, S, 1, 1).expand(B, S, num_heads, head_dim)
    k_cache.scatter_(1, idx, k.to(k_cache.dtype))
    v_cache.scatter_(1, idx, v.to(v_cache.dtype))

    # Build key-padding + (optional) causal mask.
    key_pos = torch.arange(max_seq_len, device=q.device).view(1, 1, max_seq_len)  # [1,1,M]
    valid_len = (cache_seqlens.view(B, 1) + S).view(B, 1, 1)                       # [B,1,1]
    key_valid = key_pos < valid_len                                               # [B,1,M]
    if causal:
        q_abs = pos.view(B, S, 1)                                                 # [B,S,1] absolute query pos
        key_valid = key_valid & (key_pos <= q_abs)                               # [B,S,M]
    attn_mask = torch.where(
        key_valid.unsqueeze(1),  # [B,1,S_or_1,M]
        torch.zeros((), device=q.device, dtype=torch.float32),
        torch.full((), NEG_INF, device=q.device, dtype=torch.float32),
    )

    # [B, S, H, D] -> [B, H, S, D]
    q_ = q.permute(0, 2, 1, 3).to(torch.float32)
    k_all = k_cache.permute(0, 2, 1, 3).to(torch.float32)
    v_all = v_cache.permute(0, 2, 1, 3).to(torch.float32)

    out = F.scaled_dot_product_attention(q_, k_all, v_all, attn_mask=attn_mask)
    # [B, H, S, D] -> [B, S, H, D]
    return out.permute(0, 2, 1, 3).to(q.dtype)
