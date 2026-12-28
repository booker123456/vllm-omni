# Vidu S3 Avatar Pro on Ascend 950DT

[Source at 7fcdc9927a034446ecd7e440afade015d66ab57d](https://github.com/booker123456/vllm-omni/commit/7fcdc9927a034446ecd7e440afade015d66ab57d) · [PR #12716](https://github.com/vllm-project/vllm-omni/pull/12716)

These are synthetic-input measurements of projection, MoE and single denoising forward calls. No video, prompt text, user data, host addresses or checkpoints are needed to verify the saved samples. The separate [earlier serving comparison](https://github.com/booker123456/vllm-omni/tree/bdf1e57e215b9eb6282fb086a0d4a73fa40ca4d6) predates the NZ option.

## Verify

In a writable copy run `shasum -a 256 -c SHA256SUMS` and `python3 verify.py` with Python 3.10+. This checks record counts, medians, observed kernel layouts, isolated controls and 26 pairs of output slices. It regenerates `results.csv`. A positive latency reduction means NZ was faster. All times are in milliseconds per call, using the slowest rank and reporting the median across 12 measured rounds. Conversion and host copies are outside timing. The median changes at backbone scope are small and this test does not measure user-visible video latency.

- `first.jsonl` and `layer.jsonl` contain two separate runs of the same block-1 projection and MoE tests. Four warmups, then 12 alternating ND/NZ rounds with 5 calls per MoE batch or 30 per projection. The second run also saves activation slices and source hashes. Statistics cover the four ranks. Counted mismatches compare the BF16 bits. Projection inputs may be replicated across ranks.
- `backbone.jsonl` covers all 29 Avatar Pro backbone blocks. For each layout and shape the runner makes 3 warmup calls followed by 12 timed forwards, synchronizing before and after each. It reuses the loaded model, runs ND first, then packs 289 dense and 56 grouped weights on each rank once and runs NZ. `pack_s` is the max across ranks in seconds. `peak` is peak allocated GiB per device, max across ranks. The native TP control uses the same weights and disables the fused runner in the harness.
- The output metric is `norm(a-b) / norm(a)` in FP32. `repeat_l2` reports min, median and max for 66 pairs within a format. `cross_l2` gives the same statistics for all 144 ND/NZ pairs. `mismatch` and `last_l2` refer to the last timed pair. The full backbone output is replicated, so these measurements use rank 0. The layer benchmark compares the full distributed BF16 output once per pair after warmup.
- Each file under `samples/` holds the first 256 contiguous values from rank 0 in little-endian format. `.bf16` files are from the second layer run. `.f32` files are from timed backbone calls 0 and 11 or the separate fixed-order control. Sample errors need not match the full-output metrics. No raw model weights are included.

## Diagnose drift

`nd_rerun` traces the input relative L2 and top-8 expert set changes at all 28 routed MLPs, starting with the first routed block. The comparison uses two ND forwards at 4,128 tokens. `operator_control` reruns the same inputs and scales using NZ and the same weight unpacked to ND. It counts only valid grouped rows, excluding unused capacity on EP ranks. It repeats the FC2 and routing kernel within each layout, before and after casting the FP32 result to BF16. The 1e-6 bound in the script checks local FP32 relative L2 only. It is not a full-model quality threshold.

`stable_l2` and `stable_mismatch` compare layouts in a diagnostic run that replaces the combined FC2 and routing call with grouped BF16-output matmul and a fixed-order FP32 weighted sum. It changes the arithmetic as well as the reduction order. It isolates the combined operation without proving which internal instruction caused the variation. No tracing, replay or control runs are included in timings or shipped runtime code.

## Reproduce

Use four Ascend 950DT devices with driver 25.6.rc3.1, PyTorch 2.13.0+cpu, torch-npu 2.13.0.post1, vLLM 0.35.0+empty and [MindIE-SD with exact GELU](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108). The API and MoE source hashes are in `layer.jsonl`. Use the released Avatar Pro BF16 backbone with online MXFP8, batch one, seed 42, synthetic BF16 inputs and no KV history or references. Prompt length 128, audio length 32, video shape `[1,48,3,32,43]` or `[1,48,3,64,86]`, timestep 0.75. The layer script uses independently seeded inputs of width 4,096. No quantized weights are saved.

From the pinned source checkout with four idle devices visible, use a separate writable copy of the evidence directory for outputs. The scripts use the production modules. The standalone harness provides rank metadata and invokes the pipeline packing helper after model construction. Published scripts use an environment variable for the checkpoint and omit local paths. The original run retained 16,384 values per local sample. This bundle and the supplied scripts keep the first 256 for download.

```bash
export VIDU_PRO_BACKBONE="$MODEL/avatar-pro/backbone/bf16"
export PYTHONPATH="$PWD:$PYTHONPATH" HF_HUB_OFFLINE=1
export HCCL_DETERMINISTIC=strict HCCL_ALGO=allgather:mesh OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m torch.distributed.run --nproc_per_node=4 "$COPY/layer.py"
python -m torch.distributed.run --nproc_per_node=4 "$COPY/backbone.py"
```

The JSON records are prefixed with `NZTEST ` and `NZFULL ` respectively. Fused repeats can differ even with strict HCCL determinism.
