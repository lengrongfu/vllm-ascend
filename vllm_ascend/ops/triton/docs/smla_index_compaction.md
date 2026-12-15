# Sparse MLA KPool index compaction

## Description

- **Function**. Sort each row of GLM-5.3 KPool indices, compact present positions and optionally refresh the selected lengths.
- **Formula**. For a row `x`, let `p = sort(x)[0 <= sort(x) < INT32_MAX]`. The result is `p` followed by `-1` padding. When requested, the length is `len(p)` for a scheduled row and zero otherwise.
- **Algorithm flow**. The input is sorted as signed int32. A Triton program per row finds the first nonnegative position and counts present indices. It loads that interval into the output prefix, fills the remaining columns with `-1` and optionally writes the count.
- **Supported modes**. Atlas 950DT BF16 Sparse Flash MLA on Ascend A5. Both eager execution and ACL Graph use device-resident row masks.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `indices` | Input | KPool selection, including negative padding and the int32 maximum sentinel | int32 | ND |
| `lengths` | Output, optional | Selected count for each scheduled row | int32 | ND |
| `valid` | Input, optional | Scheduled rows | bool | ND |
| Return value | Output | Sorted selection with a contiguous valid prefix | int32 | ND |

## Constraints

- The SFA fast path supports shapes `[N, 1, 2051]` for `1 <= N <= 4096`. The index tensor's last dimension has stride 1.
- When counting, `lengths` and `valid` are contiguous `[N, 1]` tensors on the same NPU as the selection.
- A per-forward sparse MLA plan hit uses the compaction-only mode for up to 128 rows.

## Origin and Differences

- **Origin**. Ascend implementation of the existing PyTorch SFA index sorting and padding sequence.
- **Differences**. The signed sort removes the input sentinel replacement. A row program combines the padding placement and optional metadata count.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_smla_index_compaction.py
PYTHONPATH=. python benchmarks/benchmark_smla_index_compaction.py
```
