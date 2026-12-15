# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _compact_sorted_indices(
    sorted_indices, output, lengths, valid, stride: tl.constexpr, width: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    columns = tl.arange(0, block)
    base = sorted_indices + row * stride
    values = tl.load(base + columns, columns < width, other=2147483647)
    first = tl.sum((values < 0).to(tl.int32), 0)
    count = tl.sum(((values >= 0) & (values < 2147483647)).to(tl.int32), 0)
    selected = tl.load(base + first + columns, columns < count, other=-1)
    tl.store(output + row * width + columns, selected, columns < width)
    if lengths is not None:
        tl.store(lengths + row, tl.where(tl.load(valid + row), count, 0))


def compact_smla_indices(
    indices: torch.Tensor, lengths: torch.Tensor | None = None, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """Sort a KPool selection and move negative padding behind valid indices."""
    signed = indices.sort(dim=-1).values
    compact = torch.empty_like(signed, memory_format=torch.contiguous_format)
    _compact_sorted_indices[(indices.size(0),)](
        signed, compact, lengths, valid, signed.stride(0), indices.size(-1), triton.next_power_of_2(indices.size(-1))
    )
    return compact
