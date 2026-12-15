# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare KPool head projection precision and latency on an Ascend A5."""

import statistics
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend


def elapsed_us(fn):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(250):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 4


@torch.inference_mode()
def main():
    torch.manual_seed(1234)
    weight = torch.randn((160, 4096), dtype=torch.bfloat16, device="npu") * 0.01
    state = SimpleNamespace(
        _use_bf16_head_projection=True,
        head_dim=128,
        wk_weights_proj=SimpleNamespace(weight=weight),
        _head_weight_f32=weight[128:].float(),
    )
    for rows in (1, 8, 16, 17):
        x = torch.randn((rows, 4096), dtype=torch.bfloat16, device="npu")

        def reference(x=x):
            return F.linear(x.float(), state._head_weight_f32)

        def candidate(x=x):
            return Glm5NextKPoolIndexerBackend._project_head_weights(state, x)

        expected = reference()
        actual = candidate()
        atol = 1e-5 if rows <= 16 else 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
        max_error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual.bfloat16(), expected.bfloat16())
        samples = [[], []]
        for repeat in range(7):
            for arm in (repeat % 2, 1 - repeat % 2):
                fn = (reference, candidate)[arm]
                for _ in range(20):
                    fn()
                samples[arm].append(elapsed_us(fn))
        base, opt = map(statistics.median, samples)
        print(f"rows={rows} heads=32 baseline_us={base:.3f} candidate_us={opt:.3f} max_fp32_abs_error={max_error:.3g}")


if __name__ == "__main__":
    main()
