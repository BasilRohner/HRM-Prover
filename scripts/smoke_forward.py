"""Gate G2: CPU forward/backward/overfit smoke for the full HRM training path.

Builds a tiny HRM + LMHead, constructs a packed PrefixLM batch exactly as
`dataset_new._load_batch` does, and overfits a handful of (instruction ->
tactic) samples. Exercises: SDPA attention backend, HRM H/L recurrence + bp
warmup, ScaledEmbedding/LMHead cross-entropy, and the AdamATan2 optimizer.

Run (CPU): `HRM_ATTN=sdpa python scripts/smoke_forward.py`
Passes if response-token loss falls toward ~0, response-token accuracy reaches
1.0, and no NaN/Inf appears.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from models.common import IGNORE_LABEL_ID, wrap_tensor
from models.flash_attention_prefixlm_v2 import compute_aux_seq_tensors_scalars
from models.adam_atan2 import AdamATan2
from utils.functions import load_model_class

BATCH_MAX_LENGTH = 96


def build_packed_batch(samples, batch_max_length=BATCH_MAX_LENGTH):
    """Replicate dataset_new.V1Dataset._load_batch for a list of (inst_ids, resp_ids).

    Mirrors the PrefixLM layout: inputs = inst + resp[:-1]; labels = IGNORE over
    instruction + full response; position_ids continuous; only the response is
    supervised (target_only=True).
    """
    inputs, labels, position_ids = [], [], []
    seqlens_i, seqlens_o = [], []
    for inst, resp in samples:
        i = np.asarray(inst, dtype=np.int32)
        o = np.asarray(resp, dtype=np.int32)
        inputs.append(i)
        inputs.append(o[:-1])
        labels.append(np.full(len(i) - 1, IGNORE_LABEL_ID, dtype=np.int32))
        labels.append(o)
        position_ids.append(np.arange(len(i), dtype=np.int32))
        position_ids.append(np.arange(len(i), len(i) + len(o) - 1, dtype=np.int32))
        seqlens_i.append(len(i))
        seqlens_o.append(len(o) - 1)

    batch = {
        "inputs": np.concatenate(inputs, dtype=np.int32),
        "labels": np.concatenate(labels, dtype=np.int32),
        "position_ids": np.concatenate(position_ids, dtype=np.int32),
    }
    pad = batch_max_length - batch["inputs"].shape[0]
    assert pad >= 0, f"packed length {batch['inputs'].shape[0]} exceeds {batch_max_length}"
    if pad > 0:
        batch["inputs"] = np.pad(batch["inputs"], (0, pad))
        batch["labels"] = np.pad(batch["labels"], (0, pad), constant_values=IGNORE_LABEL_ID)
        batch["position_ids"] = np.pad(batch["position_ids"], (0, pad))

    tensors, scalars = compute_aux_seq_tensors_scalars(
        np.asarray(seqlens_i, dtype=np.int32), np.asarray(seqlens_o, dtype=np.int32),
        batch_max_length,
    )
    out = {k: torch.from_numpy(v) for k, v in (batch | tensors).items()}
    # Scalars pass as (wrapped) CPU tensors, matching pretrain.py's batch_info path.
    out |= {k: wrap_tensor(torch.tensor(v)) for k, v in scalars.items()}
    return out


def main():
    torch.manual_seed(0)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29555")
    import torch.distributed as dist
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    vocab_size = 256
    cfg = {
        "max_seq_len": BATCH_MAX_LENGTH,
        "n_layers": 4, "hidden_size": 64, "num_heads": 4, "expansion": 4.0,
        "attn_type": "prefixlm", "init_type": "lecun_normal",
        "norm_type": "pre", "norm_eps": 1e-6, "pos_emb_type": "rope", "rope_theta": 10000.0,
        "half_layers": True, "H_cycles": 2, "L_cycles": 3, "H_override": {},
        "bp_warmup_ratio": 0.0, "bp_min_steps": 2, "bp_max_steps": 5,
        "vocab_size": vocab_size, "target_only": True,
    }

    model = load_model_class("baselines.hrm_nocarry_bp_warmup@HierarchicalReasoningModel")(cfg)
    model = load_model_class("lm_head@LMHead")(model, cfg)
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e3:.1f}K (tiny smoke config)")

    optim = AdamATan2(model.parameters(),
                      lr=torch.tensor(3e-3), betas=(0.9, 0.95), weight_decay=0.0, ema=None)

    # A few memorizable (instruction -> response) samples over a toy vocab.
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(4):
        inst = rng.integers(10, 200, size=int(rng.integers(4, 8))).tolist()
        resp = rng.integers(10, 200, size=int(rng.integers(2, 5))).tolist()
        samples.append((inst, resp))
    batch = build_packed_batch(samples)

    first_loss = last_loss = None
    for step in range(120):
        _, loss, metrics = model(carry=None, batch=batch, bp_steps=5)
        loss.backward()
        optim.step()
        optim.zero_grad()
        if not torch.isfinite(loss):
            raise SystemExit(f"NON-FINITE loss at step {step}: {loss}")
        if step == 0:
            first_loss = loss.item()
        last_loss = loss.item()
        if step % 20 == 0 or step == 119:
            print(f"  step {step:3d}  loss={loss.item():.4f}  "
                  f"acc={metrics['accuracy'][0].item()/max(1,metrics['accuracy'][1].item()):.3f}  "
                  f"exact={metrics['exact_accuracy'][0].item():.0f}/{metrics['exact_accuracy'][1].item():.0f}")

    acc = metrics["accuracy"][0].item() / max(1, metrics["accuracy"][1].item())
    print(f"first_loss={first_loss:.4f} -> last_loss={last_loss:.4f}, final response-token acc={acc:.3f}")
    dist.destroy_process_group()

    assert last_loss < 0.05, f"overfit loss too high: {last_loss}"
    assert acc > 0.99, f"overfit accuracy too low: {acc}"
    print("G2 PASS: full HRM training path overfits a tiny batch on CPU (SDPA), no NaN.")


if __name__ == "__main__":
    main()
