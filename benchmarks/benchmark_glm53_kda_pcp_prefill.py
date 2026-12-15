# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run with torchrun --standalone --nproc-per-node=8."""

import argparse
import os
import statistics
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-format", type=str.upper, choices=("ND", "NZ"), default="NZ")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 8
    try:
        torch.manual_seed(1234 + rank)
        device = torch.device("npu", rank)
        for rows in (1536, 2560, 4096):
            local = torch.randn((rows, 4096), dtype=torch.bfloat16, device=device)
            weight = torch.randn((3336, 4096), dtype=torch.bfloat16, device=device).mul_(0.01)
            if args.weight_format == "NZ":
                weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
            # Reverse the PCP tail chunks while retaining the head chunks.
            head = torch.arange(rows * 8, device=device).view(8, 2, rows // 2)
            restore = torch.cat((head[:, 0].flatten(), head[:, 1].flip(0).flatten()))
            layer = SimpleNamespace(
                pcp_size=8,
                pcp_group=SimpleNamespace(world_size=8, device_group=dist.group.WORLD),
                in_proj_qkvbfg_a=SimpleNamespace(weight=weight),
            )
            context = SimpleNamespace(additional_kwargs={})

            def reference(local=local, rows=rows, restore=restore, weight=weight):
                gathered = local.new_empty((rows * 8, 4096))
                dist.all_gather_into_tensor(gathered, local)
                return F.linear(gathered[restore], weight)

            def candidate(layer=layer, local=local, restore=restore):
                return Glm5NextLinearAttention._project_pcp_prefill(layer, local, restore)

            with patch("vllm_ascend.models.glm5next.kda.get_forward_context", return_value=context):
                torch.testing.assert_close(candidate(), reference(), rtol=0, atol=0)
                samples = [[], []]
                for repeat in range(7):
                    for arm in (repeat % 2, 1 - repeat % 2):
                        fn = (reference, candidate)[arm]
                        for _ in range(3):
                            fn()
                        dist.barrier()
                        torch.npu.synchronize()
                        start = perf_counter()
                        for _ in range(20):
                            fn()
                        torch.npu.synchronize()
                        elapsed = torch.tensor((perf_counter() - start) / 20, device=device)
                        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                        samples[arm].append(elapsed.item() * 1e3)
                if rank == 0:
                    base, opt = map(statistics.median, samples)
                    print(
                        f"tokens={rows * 8} format={args.weight_format} baseline_ms={base:.4f} candidate_ms={opt:.4f}",
                        flush=True,
                    )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
