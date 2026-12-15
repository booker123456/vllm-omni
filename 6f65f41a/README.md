# MiniMax H3 video VAE on four Ascend 950DT devices

Three fresh service processes ran sequentially on the same four devices. The model, adapter, quantization, parallelism and request order stayed fixed. Each server started with its own empty `TORCH_EXTENSIONS_DIR`. No other system caches were cleared. The first request includes work performed on first use, with no separate compilation timer.

| Directory | Source revision | Execution |
|---|---|---|
| base | `9a6e95f1633b39bacfd3268ec3b145e6b40b3212` | Existing MXFP8 projections and separate SwiGLU |
| vae | `6f65f41aec5b651115dc45eca2069a32f90f3d6c` | Real A5 QuantMM, SwiGLU and requantization |
| fallback | `6f65f41aec5b651115dc45eca2069a32f90f3d6c` | Injected legacy signature, real split computation |

The benchmark compared the Git blob IDs of all files in the production package against both revisions before serving. The launcher checked imports against those source directories. Package metadata for the installed Omni wheel is stale. All three arms set `video_vae_fused_ops=true` to keep existing VAE optimizations such as RMSNorm and RoPE fixed. Turning off the entire flag would change these as well.

## Reproduction

Use MiniMax H3 FL2VA with the four-step FlashGen adapter at runtime, four reserved 96 GiB Ascend 950DT devices, driver 25.6.rc3.1, CANN 9.3.0, cann_ops_nn 1.0.1, PyTorch 2.13.0+cpu, TorchNPU 2.13.0.post1, MindIE-SD 3.3.4, vLLM 0.35.0+empty and vLLM-Ascend 0.30.0.post2.dev232+ge1ee54b6c. Load the Ascend environment first. Use a free loopback port and substitute the paths and allocated device IDs below.

```bash
export H3_MODEL=/path/to/MiniMax-H3
export H3_LORA=/path/to/minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
export H3_PORT=30000
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_ALGO=allgather:mesh
export MINDIE_SD_FA_TYPE=ascend_laser_attention VLLM_OMNI_MINIMAX_H3_DISABLED_AUDIO_TCONV_CONV1D=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export EVIDENCE=/path/to/6f65f41a
```

For each arm, start a fresh shell with these variables and set `SOURCE` to the matching checkout. Use the harness only on the third run.

```bash
cd "$SOURCE"
export TORCH_EXTENSIONS_DIR="$(mktemp -d)"
export PYTHONPATH="$SOURCE:$PYTHONPATH"
# Third run only
# export PYTHONPATH="$EVIDENCE/harness:$PYTHONPATH"
python "$EVIDENCE/reproduce.py" serve
```

From a client shell with the same model, adapter and port, run `python "$EVIDENCE/reproduce.py" base-run` after the health endpoint is ready. Stop the service and repeat with `vae-run`, then `fallback-run`. The script captures the serving flags, multipart requests, response headers, MP4s and curl wall times. Device allocation, environment setup, process management and log collection are host-specific.

The fallback fixture in [harness/sitecustomize.py](harness/sitecustomize.py) changes only the Python callable returned to this VAE module after normal runtime discovery. Its signature rejects the new activation keyword. Python raises a real TypeError before entering the stub. The code under test must recognize the error, disable further fused attempts in that process and produce the video using the existing MLP. This simulates a legacy interface on the installed runtime. It does not test a second CANN distribution.

## Verification

- [records.jsonl](records.jsonl) contains response stage metrics, per-rank diffusion times, synchronous HTTP times, request IDs, rank 0 peak reserved MiB and output SHA-256. [Dispatch log excerpts](dispatch.txt) identify the two execution paths.
- `python metrics.py` rebuilds [timings.csv](timings.csv) and prints P50 and maximum per metric. Exclude the first request and one warm-up. Use sail1 through sail10 as repeated timing samples. The cycling and cooking cases each have one sample per arm and are used for quality only.
- HTTP includes the full MP4 download. Video VAE uses `MiniMaxH3Pipeline.video_vae.decode_chunks` including synchronization. The enclosing `_decode_video_to_mp4` also includes the writer. These times overlap. DiT uses the slowest profiled rank.
- `python quality.py` with FFmpeg on PATH verifies hashes, decodes both streams from each original, checks timestamps, compares stereo s16le PCM and computes PSNR and SSIM on the decoded full-resolution video frames. See [quality.json](quality.json). Every request with the same seed within an arm produced a byte-identical MP4. We verified all 42 hashes against the generated files on the host. The three prompts in each arm correspond to the files in that arm’s directory. They match existing Git blobs from the earlier four-device run, so the originals and previews are deduplicated. Request IDs, timings, dispatch logs and quality checks come from this run. Side-by-side previews use the base audio and are excluded from the metrics.
