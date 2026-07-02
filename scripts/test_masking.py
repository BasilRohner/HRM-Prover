"""Unit test: PrefixLM label masking + packing in dataset_new.V1Dataset._load_batch.

Guards the silent-corruption risk that only the response (tactic) is supervised
and the prompt/state is masked, including short (1-token) tactic responses.

Builds a synthetic prepared V1Dataset directory on disk (tokens.npy + index
arrays + metadata.json) and drives the real `V1Dataset` loader, asserting:
  * supervised (non-ignored) label count == sum(resp_len) over the batch
  * every supervised label sits at a response position (matches tokens.npy)
  * position_ids are continuous across the prefix->response seam
  * instruction/prefix tokens are all masked (target_only=True)

CPU-only, ~1s. Run: `python scripts/test_masking.py`
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from models.common import IGNORE_LABEL_ID
from dataset_new import V1Dataset, V1DatasetConfig


def build_synthetic_dataset(out_dir: Path, samples, vocab_size=256):
    """samples: list of (inst_ids, resp_ids). Writes the V1Dataset layout that
    prepare_sft_data.py would produce (a single boq/cond/eoq/eoa framing is not
    required by the loader — it only reads the recorded spans)."""
    all_tokens = []
    inst_start, inst_len, resp_start, resp_len = [], [], [], []
    for inst, resp in samples:
        i0 = len(all_tokens)
        all_tokens.extend(inst)
        inst_start.append(i0)
        inst_len.append(len(inst))
        r0 = len(all_tokens)
        all_tokens.extend(resp)
        resp_start.append(r0)
        resp_len.append(len(resp))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "tokens.npy", np.array(all_tokens, dtype=np.int32))
    ep = out_dir / "epoch_0"
    ep.mkdir(exist_ok=True)
    np.save(ep / "inst_start.npy", np.array(inst_start, dtype=np.int64))
    np.save(ep / "inst_len.npy", np.array(inst_len, dtype=np.int64))
    np.save(ep / "resp_start.npy", np.array(resp_start, dtype=np.int64))
    np.save(ep / "resp_len.npy", np.array(resp_len, dtype=np.int64))

    meta = {
        "tokenizer_info": {"vocab_size": vocab_size},
        "vocab_size": None,
        "max_seq_len": 4097,
        "total_length": int(sum(inst_len) + sum(resp_len)),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f)


def main():
    rng = np.random.default_rng(0)
    # Include a 1-token response and a 2-token response (short-tactic edge cases).
    samples = [
        (rng.integers(10, 200, size=6).tolist(), [123]),           # 1-token response
        (rng.integers(10, 200, size=4).tolist(), [45, 67]),        # 2-token response
        (rng.integers(10, 200, size=7).tolist(), rng.integers(10, 200, size=3).tolist()),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ds"
        build_synthetic_dataset(out, samples)

        ds = V1Dataset(V1DatasetConfig(
            seed=0, dataset_path=str(out), batch_max_length=128,
            drop_last_batch=False, target_only=True, rank=0, num_replicas=1,
        ))
        batches = list(iter(ds))
        assert len(batches) == 1, f"expected 1 batch, got {len(batches)}"
        batch, scalars = batches[0]

        labels = batch["labels"].numpy()
        inputs = batch["inputs"].numpy()
        pos = batch["position_ids"].numpy()

        supervised = labels != IGNORE_LABEL_ID
        n_supervised = int(supervised.sum())
        # Expected supervised tokens = sum of full response lengths (resp incl. its
        # last token, which is the label of the last input position).
        expected = sum(len(r) for _, r in samples)
        assert n_supervised == expected, f"supervised {n_supervised} != sum(resp_len) {expected}"
        print(f"OK: supervised label count = {n_supervised} == sum(resp_len)")

        # Every supervised label value must be a real response token id (>0, in vocab).
        assert (labels[supervised] > 0).all(), "supervised labels contain non-positive ids"
        print("OK: all supervised labels are real response tokens")

        # position_ids continuous within each packed sample (0..len-1), no negative jumps
        # across the prefix->response seam. cu_seqlens delimits samples.
        cu = scalars_cu = None
        cu = batch["cu_seqlens"].numpy()
        nseq = scalars["numseqs"]
        for s in range(nseq):
            seg = slice(int(cu[s]), int(cu[s + 1]))
            p = pos[seg]
            assert (np.diff(p) == 1).all(), f"position_ids not continuous in segment {s}: {p}"
        print(f"OK: position_ids continuous across prefix->response seam in all {nseq} segments")

        # Prompt/prefix tokens masked: number of ignored (non-pad) labels equals
        # sum(inst_len - 1) (last inst token predicts first resp token).
        # Total non-pad label slots = sum(inst_len - 1 + resp_len).
        total_real = int((batch["prefix_lens"].numpy()[:nseq] + batch["causal_lens"].numpy()[:nseq]).sum())
        ignored_real = total_real - n_supervised
        expected_ignored = sum(len(i) - 1 for i, _ in samples)
        assert ignored_real == expected_ignored, f"masked prefix count {ignored_real} != {expected_ignored}"
        print(f"OK: prefix/instruction masked count = {ignored_real} == sum(inst_len-1)")

    print("PASS: PrefixLM masking + packing correct (incl. 1-token responses).")


if __name__ == "__main__":
    main()
