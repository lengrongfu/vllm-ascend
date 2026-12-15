# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare PCP8 host layout times and assert metadata equivalence."""

import argparse
import statistics
import timeit
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager

INDICES = ("_hidden_restore_idx", "_padded_gather_idx", "_gathered_kv_write_mask")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manager = object.__new__(AscendPCPManager)
    manager.pcp_world_size = 8
    manager.dcp_world_size = 1
    manager.shard_decode_requests = True
    manager.device = torch.device(args.device)

    def copy_to_device(array, *, device):
        return torch.from_numpy(array).to(device, non_blocking=True)

    def run():
        for requests, width, padding in ((1, 1, None), (8, 6, 12), (16, 6, 24), (16, 8, None), (17, 6, None)):
            widths = np.full(requests, width, dtype=np.int32)
            params = (widths, widths + 1024, np.zeros(requests, dtype=bool), np.arange(requests + 1) * width, padding)

            def reference(params=params):
                return PCPManager._build_batch_layout(manager, *params)

            def candidate(params=params):
                return manager._build_batch_layout(*params)

            segments = reference()
            expected = [getattr(manager, field).clone() for field in INDICES]
            assert candidate() == segments
            for field, value in zip(INDICES, expected, strict=True):
                torch.testing.assert_close(getattr(manager, field), value, rtol=0, atol=0)
            if requests == 17:
                continue
            samples = [timeit.repeat(fn, number=2000, repeat=7) for fn in (reference, candidate)]
            base, opt = [statistics.median(times) * 500 for times in samples]
            print(f"requests={requests} width={width} baseline_us={base:.3f} candidate_us={opt:.3f}")

    if args.device == "cpu":
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", new=copy_to_device),
            patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", new=copy_to_device),
        ):
            run()
    else:
        run()


if __name__ == "__main__":
    main()
