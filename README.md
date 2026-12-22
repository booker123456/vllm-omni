# PR #12716 · Vidu S3 Pro on Ascend 950DT

Measured source [fdd7c88a](https://github.com/booker123456/vllm-omni/commit/fdd7c88a7d5bef267f5b59fdb270bac9f38e6d8a). This branch holds review evidence only. No checkpoint files are included.

## Verify or rerun the layer comparison

From this directory run `shasum -a 256 -c SHA256SUMS` and `python3 verify.py` (Python 3.10+). Compare with sample_metrics.txt. Each little-endian .bf16 file contains the first 16 contiguous rows of the gathered output (16 × 4,096 BF16 elements). Sample metrics differ from the full-output metrics in measurements.jsonl. The latter contains environment identifiers, input and router hashes, full activations' SHA-256 and error metrics, then 12 five-call batch times per configuration in ms/call, reduced by max over ranks. bf16/mx denote native TP, _sd denotes fused TP and _ep denotes fused static EP. All 12 final repeat hashes matched the initial outputs in this run. The sample_sha entries identify the published 16-row slices, verified against the new run.

To produce full outputs in a **separate writable copy** of this evidence directory, run from the source checkout with four visible A5 devices and the Avatar Pro BF16 checkpoint. Use the [950DT setup](https://github.com/booker123456/vllm-omni/blob/fdd7c88a7d5bef267f5b59fdb270bac9f38e6d8a/recipes/GensPI/Vidu-S3-NPU-950DT.md), PyTorch 2.13.0, torch-npu 2.13.0.post1, vLLM 0.35.0 and MindIE-SD with [non-gated GELU](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108). The first three records identify the runtime and hash the checkpoint configuration and installed MindIE-SD API source file. Full tensors replace sample files next to the script. The script checks that the Vidu module is loaded from the current checkout.

```bash
export VIDU_BF16="$MODEL/avatar-pro/backbone/bf16"
export PYTHONPATH="$PWD:$PYTHONPATH" HCCL_DETERMINISTIC=strict HCCL_ALGO=allgather:mesh OMP_NUM_THREADS=2
python -m torch.distributed.run --nproc_per_node=4 "$COPY/bench_ep.py" fused
```

## Comparison with the preceding implementation

[Earlier measurements and serving previews](https://github.com/booker123456/vllm-omni/tree/bdf1e57e215b9eb6282fb086a0d4a73fa40ca4d6) use 35e1dcfb. The subsequent 3b8c297b revision changed tests only. The new layer run used the exact source and test files committed as fdd7c88a.

The input, route and score hashes agreed at both lengths. Eleven of twelve full output hashes agreed between runs. For fused MXFP8 TP4 at 4,128 tokens, a direct comparison of the two full BF16 tensors found one differing element out of 16,908,288. At zero-based row 1184, channel 3593, the value changed from -0.0120849609375 to -0.01220703125. This position is outside the 16-row samples. The previous run also reported a repeat mismatch for this configuration. These observations do not isolate the cause.

This branch contains the new layer benchmark only. The 241-frame serving test was performed on the earlier revision.
