# Ascend 950DT streaming verification on [497ecd62](https://github.com/vllm-project/vllm-omni/commit/497ecd621862fcb137387ea446b8f44aee25256c)

On December 14, 2026, all four quantized variants completed a real-weight WebSocket request through `/v1/realtime/video`. Each request used the official example inputs, preset `512`, seed `42`, and 37 frames at 24 fps. All four returned `session.done` with `stopped=false`. The counts include the trailer.

| Variant | Backbone / refiner | 950DTs | Output | Messages | Evidence |
| --- | --- | ---: | --- | ---: | --- |
| Avatar Mini | INT8 / INT8 | 1 | 768 × 1376, AAC | 4 | [MP4](recordings/avatar-mini/output.mp4) · [Trace](recordings/avatar-mini/stream.txt) |
| Avatar Pro | W4A8 / INT8 | 4, TP4 | 768 × 1376, AAC | 4 | [MP4](recordings/avatar-pro/output.mp4) · [Trace](recordings/avatar-pro/stream.txt) |
| Editing Mini | INT8 / INT8 | 1 | 832 × 1248, video only | 11 | [MP4](recordings/editing-mini/output.mp4) · [Trace](recordings/editing-mini/stream.txt) |
| Editing Pro | W4A8 / INT8 | 4, TP4 | 832 × 1248, video only | 11 | [MP4](recordings/editing-pro/output.mp4) · [Trace](recordings/editing-pro/stream.txt) |

Each H.264 MP4 decoded to 37 distinct frames over 1.542 seconds. No frame had a mean 8-bit grayscale value below 1. Both Avatar tracks started at the video origin and decoded to 75,024 samples at 48 kHz. Their PCM hashes matched. Decoded audio extended 21.33 ms past the video, less than one frame. The four playback files matched their server-side SHA-256 hashes.

The run used `quay.io/ascend/vllm-omni:v0.35.0rc1-a5`, vLLM 0.35.0, PyTorch 2.13.0 and TorchNPU 2.13.0.post1. The source archive was pinned to the PR head. Runtime imports and the Git trees for the package, examples and tests were verified. Workers used `HCCL_ALGO=allgather:mesh` and `HCCL_DETERMINISTIC=strict`. This run covered the default quantized models. Earlier BF16 runs remain separate.

[Decoded results and checksums](recordings/results.json) · [Input hashes](recordings/inputs.json) · [Checkpoint manifest](recordings/checkpoints.tsv) · [Verification script](recordings/verify.py)

**Test scope and limitations.** The combined Vidu S3 pipeline, kernel and segmented KV suites had 167 passes, 34 skips and [two failures](head-tests.txt) on this head with `--noconftest -o addopts=`. The unified attention assertion also failed on [the base revision](base-tests.txt). The FP8 configuration test uses a mock checkpoint loader that does not accept the new precision arguments. The same test passed on the base revision. After successful streaming, the external test wrapper timed out waiting for server shutdown. No inference workers remained and all device reservations were released.

## Verify playback

Use Python 3.13 with PyAV 19.1.0 and NumPy 2.5.5 for the recorded RGB and PCM hashes. Codec library versions can affect decoded hashes. Run the following from this directory.

```sh
python recordings/verify.py
```

The verifier checks MP4 and trace hashes, frame timestamps, resolution, decoded content, audio timing, chunk sequence and the terminal WebSocket message. The traces retain the request, chunk records and completion event. They omit host paths, request IDs and unrelated control traffic. Each variant includes the deployment YAML used by the server. Client times describe a single run with Mini and Pro executing concurrently on disjoint cards.

## Reproduce the request

Use the linked PR commit and the model snapshot in [the manifest](recordings/checkpoints.tsv). Match the six [example input hashes](recordings/inputs.json). Set MODEL and MEDIA to the snapshot and official example directory. Set CARDS to the reserved device list and VARIANT to the row name in lowercase with a hyphen, such as avatar-pro. Run the server from the repository root with EVIDENCE set to this directory.

```sh
export ASCEND_RT_VISIBLE_DEVICES="$CARDS" HF_HUB_OFFLINE=1
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export PYTHONPATH="$PWD"
vllm serve "$MODEL" --omni --host 127.0.0.1 --port "$PORT" \
  --served-model-name vidu-s3 --deploy-config "$EVIDENCE/recordings/$VARIANT/deploy.yaml" \
  --allowed-local-media-path "$MEDIA" --stage-init-timeout 1800 --init-timeout 2100
```

After the service is ready, run the client from the repository root. The helper reads the recorded prompt and media names. Choose a new output path for each request.

```sh
python "$EVIDENCE/replay.py" "$VARIANT" "$MEDIA" "$PORT" "$VARIANT-replay.mp4"
```

The run used the GitHub source archive via PYTHONPATH. The container's installed package metadata retained its earlier build identifier. Server logs for all four cases resolved the pipeline within the checked archive. The initial device-restricted containers could not enumerate NPUs. Those startup attempts produced no recordings. The successful runs used the existing NPU-enabled test container with the same image. The test harness observed worker process titles and HCCL variables. No model source patch was applied.

## Regression checks

Run the following in the same image with one leased 950DT. The image lacks pytest-asyncio, so the command bypassed repository-wide fixtures. This is a targeted run.

```sh
python -m pytest --noconftest -o addopts= -q --tb=short --disable-warnings \
  tests/diffusion/ar_diffusion/test_segmented_kv_npu.py \
  tests/diffusion/ar_diffusion/test_segmented_kv.py \
  tests/diffusion/models/vidu_s3/test_pipeline.py \
  tests/diffusion/models/vidu_s3/test_kernels.py
```

- [PR head](head-tests.txt) lists both failures on the untouched source.
- [Base comparison](base-tests.txt) reran only the two failing cases at 6b1b94eb on the same device.
