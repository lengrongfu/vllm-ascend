# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.smla_index_compaction import compact_smla_indices


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")
@pytest.mark.parametrize("rows", [1, 48, 2048, 4096])
@pytest.mark.parametrize("write_lengths", [False, True])
def test_compact_smla_indices(rows, write_lengths):
    generator = torch.Generator().manual_seed(42)
    sentinel = torch.iinfo(torch.int32).max
    storage = torch.randint(-512, 4096, (rows, 1, 2064), dtype=torch.int32, generator=generator)
    indices = storage[..., :2051]
    indices[..., ::19] = sentinel
    indices[0].fill_(-16)
    if rows > 1:
        indices[-1].clamp_(min=0, max=sentinel - 1)
    valid = torch.arange(rows).remainder(3).ne(1).view(-1, 1)
    expected = torch.where(indices >= 0, indices, sentinel).sort(dim=-1).values
    expected = torch.where(expected == sentinel, -1, expected)
    expected_lengths = (expected >= 0).sum(dim=-1, dtype=torch.int32).masked_fill(~valid, 0)
    lengths = torch.full((rows, 1), -7, dtype=torch.int32, device="npu")

    result = compact_smla_indices(
        storage.npu()[..., :2051], lengths if write_lengths else None, valid.npu() if write_lengths else None
    )
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        lengths.cpu(), expected_lengths if write_lengths else torch.full_like(expected_lengths, -7), rtol=0, atol=0
    )
