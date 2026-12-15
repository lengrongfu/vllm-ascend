# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check and measure sparse MLA index compaction on Ascend A5."""

import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.smla_index_compaction import compact_smla_indices


def elapsed_us(fn):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10


@torch.inference_mode()
def main():
    torch.manual_seed(1234)
    sentinel = torch.iinfo(torch.int32).max
    for rows in (8, 48, 128, 2048, 4096):
        indices = torch.randint(-4096, 32768, (rows, 1, 2051), dtype=torch.int32, device="npu")
        indices[..., ::31] = sentinel
        indices[0].fill_(-16)
        indices[-1].clamp_(min=0, max=sentinel - 1)
        valid = torch.arange(rows, device="npu").remainder(3).ne(1).view(-1, 1)
        lengths = torch.empty((rows, 1), dtype=torch.int32, device="npu")
        for compute_lengths in (True, False):

            def reference(indices=indices, lengths=lengths, valid=valid, compute_lengths=compute_lengths):
                selected = torch.where(indices >= 0, indices, sentinel).sort(dim=-1).values
                selected = torch.where(selected == sentinel, -1, selected)
                if compute_lengths:
                    lengths.copy_((selected >= 0).sum(dim=-1, dtype=torch.int32).masked_fill(~valid, 0))
                return selected

            def candidate(indices=indices, lengths=lengths, valid=valid, compute_lengths=compute_lengths):
                return compact_smla_indices(
                    indices, lengths if compute_lengths else None, valid if compute_lengths else None
                )

            expected = reference()
            expected_lengths = lengths.clone()
            torch.testing.assert_close(candidate(), expected, rtol=0, atol=0)
            torch.testing.assert_close(lengths, expected_lengths, rtol=0, atol=0)
            samples = [[], []]
            for repeat in range(7):
                for arm in (repeat % 2, 1 - repeat % 2):
                    fn = (reference, candidate)[arm]
                    for _ in range(10):
                        fn()
                    samples[arm].append(elapsed_us(fn))
            base, opt = map(statistics.median, samples)
            print(f"rows={rows} count={compute_lengths} baseline_us={base:.3f} candidate_us={opt:.3f}")


if __name__ == "__main__":
    main()
