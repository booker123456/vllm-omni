# Vidu S3 Avatar Pro on four Ascend 950DT devices

This is the offline residency check for [vllm-omni #12043](https://github.com/vllm-project/vllm-omni/pull/12043) at [af9634e9](https://github.com/booker123456/vllm-omni/commit/af9634e95a2b0d5cfcd1ca0925ba4839a9e83293). All four runs use native TP4. One process per rank handled three consecutive 241-frame requests per configuration. Each configuration starts a new worker group.

| Backbone + refiner, residency | First (s) | Repeat 1 (s) | Repeat 2 (s) | Repeat P50 / P100 (s) | Peak allocated per device (GiB) |
|---|---:|---:|---:|---:|---:|
| BF16 + INT8, off | 205.02 | 203.65 | 204.48 | 204.06 / 204.48 | 67.40 |
| BF16 + INT8, on | 203.55 | 140.90 | 141.71 | 141.31 / 141.71 | 77.36 |
| Both MXFP8, off | 123.24 | 119.49 | 119.98 | 119.74 / 119.98 | 38.61 |
| Both MXFP8, on | 123.74 | 53.34 | 53.35 | 53.34 / 53.35 | 48.40 |

- [BF16 backbone and native INT8 refiner](base_off/1.mp4) and [both stages in online MXFP8](mx_off/1.mp4) are the two original MP4s for 12 requests. All six outputs for a given precision pair are byte-identical, including when residency changes.
- On each rank with MXFP8 enabled, the dense and grouped counts were 481 and 56 in each nonresident request. With residency enabled, requests 2 and 3 had zero stage loads and zero weight conversions. The repeat median fell by 55.5% with a 9.79 GiB increase in peak allocation per device.
- With both stages in MXFP8, the [241-frame luma comparison](frames.csv) against BF16 + INT8 gives PSNR Y 21.91 dB and SSIM Y 0.5894. Video output differs substantially. The decoded 48 kHz audio matches. Both tracks start at zero and end at 10.042 seconds, covering 241 frames at 24 FPS (768 × 1376). Timing checks cover the track boundaries and timestamp continuity. They do not assess lip sync.

The [request table](results.csv) maps each request to its MP4. Identical files are stored once by SHA-256. Each job directory contains four JSONL files, one per rank, with three records in request order. The records preserve file sizes, hashes, stage invocation counts and times. [Decoded media checks](media.json) include frame count, frame rate, dimensions, timeline, decoded video and audio digests. [Luma comparisons](compares.json) use the second request in each run.

## How to read the results

- `mx` enables online MXFP8 for both components. `base` runs the BF16 backbone and native INT8 refiner from the same checkpoints. The suffix sets `model_config.keep_models_resident`. The comparison within each precision pair changes only that flag.
- Request 1 includes lazy conditioning and video stack loading. Requests 2 and 3 are repeats with fresh request IDs and identical inputs. There is no separate warmup. Treat the two repeats as observations of the loading lifecycle. The sample size and shared machine limit throughput conclusions.
- The timing window covers offline `ViduS3Pipeline.forward` through MP4 creation, with a device synchronization and rank barrier before and after. Process startup and file writes fall outside the timer. Rank-local stage loads are synchronized on entry and exit. The summary takes the maximum across ranks for each metric independently. Stage timers include reading, allocation, weight conversion and device transfers. Their maxima can occur on different ranks and should not be added. `refiner_convert` is included in `refiner`.
- `dense` counts calls to the online weight conversion method across both stages, skipping weights already converted. `grouped` counts loaded grouped expert projection tensors. A single tensor contains multiple experts. Both counters exclude activation quantization. `peak_gib` uses `torch.npu.max_memory_allocated()` after resetting the peak immediately before each request. It includes live resident allocations but excludes allocator reservations and other processes.
- The input is the official portrait and audio, resolution preset 512, seed 42 and default offline Avatar Pro inference schedule. Both MXFP8 settings change together relative to the baseline. Use the per-component serving and operator checks in the PR to assess the stages separately.

## Verify

Use Python 3.13 with PyAV 19.1.0 and NumPy 2.5.5 or compatible versions.

```bash
shasum -a 256 -c SHA256SUMS
python verify.py
```

The verifier checks every rank, validates every MP4 digest, walks decoded video and audio timestamps and checks for non-silent audio. It computes PSNR from the aggregate MSE and mean SSIM on nonoverlapping 8×8 blocks of full-range luma derived from 8-bit limited-range samples. These metrics include codec effects. Different FFmpeg versions can change decoded samples.

## Reproduce

Use Python 3.12.13, torch 2.13.0+cpu, torch-npu 2.13.0.post1, vLLM 0.35.0+empty, vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c and PyAV 19.0.2. Use four available Ascend 950DT devices and the [GensPI/Vidu-S3](https://modelscope.cn/models/GensPI/Vidu-S3) snapshot with the BF16 Avatar Pro backbone, released W8A8 Avatar refiner, local encoders and VAEs. [Input digests](inputs.sha256) identify the checkpoint manifests and official sample files. Place the sample files in `VIDU_ASSETS`. The script uses the same inference and instrumentation as the measured run, with paths supplied through environment variables.

```bash
export OMNI_SRC=/path/to/vllm-omni
export VIDU_MODEL=/path/to/Vidu-S3
export VIDU_ASSETS=/path/to/assets
export OUTPUT_DIR="$(mktemp -d)"
export PYTHONPATH="$OMNI_SRC" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1
for job in mx_off mx_on base_off base_on; do
    torchrun --nproc-per-node=4 --master-port=19846 run.py "$job"
done
cp verify.py "$OUTPUT_DIR/"
python "$OUTPUT_DIR/verify.py"
```
