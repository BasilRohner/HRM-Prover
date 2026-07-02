"""Unit test: MultipackDistributedBatchSampler index coverage (risk F8).

The sampler silently stops the epoch when a batch cannot be filled
(`multipack_sampler.py:164 if not is_full: break`). A single sample longer than
`batch_max_length` corrupts a batch (single-GPU) or drops the epoch tail
(multi-GPU). The invariant that prevents this is:

    max(sample_length) <= batch_max_length   (== global_batch_size per GPU)

This test asserts:
  * with the invariant satisfied and num_replicas=1, drop_last=False, coverage
    is 100% (every sample index emitted exactly once);
  * violating the invariant is detected by `check_max_length` (the guard that
    prep should apply), and demonstrably harms coverage/correctness.

CPU-only, ~1s. Run: `python scripts/test_multipack_coverage.py`
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from multipack_sampler import MultipackDistributedBatchSampler


def check_max_length(lengths: np.ndarray, batch_max_length: int) -> None:
    """Prep-time guard: no single packed sample may exceed the per-GPU token
    budget, else multipack drops/corrupts. Call this in data prep."""
    mx = int(lengths.max())
    if mx > batch_max_length:
        raise ValueError(
            f"longest packed sample is {mx} tokens but batch_max_length is "
            f"{batch_max_length}; raise global_batch_size or filter longer samples."
        )


def collect_indices(lengths, batch_max_length, num_replicas, drop_last):
    """Union of indices emitted across all ranks for one epoch."""
    seen = []
    for rank in range(num_replicas):
        s = MultipackDistributedBatchSampler(
            batch_max_length=batch_max_length, lengths=lengths,
            num_replicas=num_replicas, rank=rank, drop_last_batch=drop_last,
        )
        for batch in s.iter():
            seen.extend(batch.tolist())
    return seen


def test_full_coverage_single_gpu():
    rng = np.random.default_rng(0)
    # Adversarial mix: many tiny, several near-budget, one exactly at budget.
    budget = 512
    lengths = np.concatenate([
        rng.integers(3, 20, size=400),
        rng.integers(400, 500, size=30),
        np.array([budget]),                # exactly the budget: must still be covered
    ]).astype(np.int64)
    rng.shuffle(lengths)

    check_max_length(lengths, budget)  # invariant holds
    seen = collect_indices(lengths, budget, num_replicas=1, drop_last=False)
    coverage = len(set(seen)) / len(lengths)
    assert len(seen) == len(set(seen)), "duplicate indices emitted"
    assert coverage == 1.0, f"coverage {coverage:.4f} < 1.0 with invariant satisfied"
    print(f"OK: single-GPU coverage = {coverage*100:.1f}% ({len(seen)}/{len(lengths)}), no duplicates")


def test_multi_gpu_high_coverage():
    rng = np.random.default_rng(1)
    budget = 512
    lengths = rng.integers(3, 60, size=2000).astype(np.int64)
    check_max_length(lengths, budget)
    seen = collect_indices(lengths, budget, num_replicas=4, drop_last=True)
    coverage = len(set(seen)) / len(lengths)
    # drop_last legitimately drops <1 batch worth; expect near-total coverage.
    assert coverage >= 0.99, f"multi-GPU coverage {coverage:.4f} < 0.99"
    print(f"OK: 4-GPU coverage = {coverage*100:.1f}% (drop_last tail only)")


def test_oversize_is_detected():
    rng = np.random.default_rng(2)
    budget = 512
    lengths = rng.integers(3, 60, size=500).astype(np.int64)
    lengths[250] = budget + 1  # one oversized sample mid-stream
    try:
        check_max_length(lengths, budget)
    except ValueError:
        print("OK: check_max_length rejects an oversized sample (the prep guard)")
    else:
        raise AssertionError("check_max_length failed to reject an oversized sample")

    # And show the hazard is real: multi-GPU coverage collapses past the oversize.
    seen = collect_indices(lengths, budget, num_replicas=4, drop_last=False)
    coverage = len(set(seen)) / len(lengths)
    print(f"  (demonstrated: with oversize present, 4-GPU coverage falls to {coverage*100:.1f}%)")
    assert coverage < 1.0, "expected coverage loss from the oversized sample"


if __name__ == "__main__":
    test_full_coverage_single_gpu()
    test_multi_gpu_high_coverage()
    test_oversize_is_detected()
    print("PASS: multipack coverage guaranteed under the max-length invariant; guard detects violations.")
