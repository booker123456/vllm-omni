# Vidu S3 Avatar DAC on Ascend 950DT

Matched WebSocket replay for [vLLM-Omni #12362](https://github.com/vllm-project/vllm-omni/pull/12362).

| Avatar | CPU DAC, main | NPU DAC, candidate |
| --- | --- | --- |
| Mini, INT8, 1 device | [CPU video](videos/mini-cpu.mp4) | [NPU video](videos/mini-npu.mp4) |
| Pro, W4A8, TP4 | [CPU video](videos/pro-cpu.mp4) | [NPU video](videos/pro-npu.mp4) |

Each MP4 is the first request after one warm-up. The comparison uses one measured run per configuration. Each file carries the original driving audio. Download the files to play them if your browser does not preview fragmented MP4.

## What was compared

- CPU DAC on upstream `427d1c317bc46b14dc610b2f28f1ec1a2d5484c3` and NPU DAC on `ff09c51fc581d6e3a8d0298fcf36a62d9dc40a87` from the fork. The comparison uses the repository's released quantized paths on both sides. No experimental Triton or FusedMoE patches were applied.
- Image `quay.io/ascend/vllm-omni:v0.35.0rc1-a5` (local image ID `sha256:c7f74ee236e6cf91197aaeb830935200ada89c048572d35f1a77bb1d60766089`), vLLM 0.35.0, Ascend 950DT, driver reported by npu-smi as 25.6.rc3.1.
- The same model snapshot was used for every run. [Checkpoint manifest](weights.tsv) lists the verified files, including dependencies and unused Editing assets. Both Avatar variants use an INT8 refiner.
- One server per variant, concurrency one. Mini used physical device 1 and Pro used 4–7. Jobs overlapped on disjoint devices of the same host. The baseline ran before the candidate for each variant. The comparison uses a full warm-up (index 0) and the first measured request (index 1). Extra baseline requests issued before the run count was reduced are excluded. Realtime step execution disables the conditioning cache.
- [Request](input.json) with normalized media paths. Same 10-second conditioning window, 241 frames (13 + 19 × 12), 768 × 1376 output, 24 FPS playback, one configured inference step, seed 42. The extra frame gives 241/24 s of video.
- Official [portrait](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets/avatar_example_image.png) and [driving audio](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets/avatar_example_audio.wav) from Vidu S3. Verify both against [input hashes](inputs.sha256).

## Measurements

[Measured results](results/summary.csv) · [All requests](results/requests.csv) · [Raw chunk timings](results/chunks.csv) · [Sampled HBM](results/memory.csv) · [Video quality and timing](results/quality.csv)

Times are in seconds on the client monotonic clock, starting just before sending `session.start` on the connected socket. `first_s` ends at receipt of the first media chunk, `last_media_s` at the twentieth and `session_done_s` at the terminal message. The trailer has zero frames. The client records receipt before decoding the chunk. End-to-end delivery FPS is 241 / last_media_s. Subsequent FPS is 228 / (last_media_s − first_s). These are generation rates. Playback is always 24 FPS. No profiler was enabled.

`memory.csv` contains device-wide HBM samples from npu-smi in the interval for each request. Intervals are aligned to the last client log write minus the client-reported duration, so the boundaries are approximate. For TP4 the request peak is the largest observed value on any one device. Sampling includes other allocations on that device and can miss transient peaks. It cannot establish a minimum memory requirement.

[Comparison script](scripts/compare.py) decodes the measured pair for each model. RGB PSNR uses a single MSE over all decoded pixels and frames of each pair. The server and client outputs have H.264 video and AAC at 48 kHz. We check presentation timestamp continuity, decoded lengths, black frames (mean gray below 5 on a scale of 0–255) and the start and end offsets of audio relative to video. These checks do not measure perceptual quality or lip sync.

## Reproduce

Start from a checkout of the specified code revision in the image. Set `EVIDENCE` to this directory, `MODEL_DIR` to the local model directory and mount the two official inputs at `/media`. Use the same server and client environment for both revisions. Example for Pro, with the Mini variables shown below it.

```bash
export VARIANT=pro PORT=19698 ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
# export VARIANT=mini PORT=19697 ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict
(cd /media && sha256sum -c "$EVIDENCE/inputs.sha256")
vllm serve "$MODEL_DIR" --omni --host 127.0.0.1 --port "$PORT" \
  --served-model-name vidu-s3 --deploy-config "vllm_omni/deploy/vidu_s3_${VARIANT}_realtime.yaml" \
  --allowed-local-media-path /media --stage-init-timeout 1800 --init-timeout 2100
```

From another shell with the same variables, set `DAC=cpu` for the baseline checkout or `DAC=npu` for the candidate. This label only names the output folder. The code revision selects the placement. The [replay helper](scripts/replay.py) changes the example client's timing origin and precision and logs the terminal event. It does not modify the server.

```bash
python "$EVIDENCE/scripts/replay.py" "ab-${DAC}-${VARIANT}"
```

Run the following from the directory containing all four `ab-*` folders.

```bash
for variant in mini pro; do
  python "$EVIDENCE/scripts/compare.py" "$variant" 1
done
```

Verify the included samples and traces with Python, PyAV and NumPy.

```bash
python "$EVIDENCE/scripts/verify.py"
```

## OOM and precision checks

The [device probe](scripts/check_dac.py) uses real FP32 DAC weights with a zero speech feature stub and the same audio input. It measures the isolated audio path separately from WebSocket delivery. It injects an exception at the NPU constructor boundary and another at the first encoder forward. It verifies the CPU fallback, exact equality of the CPU retry with direct CPU features, and HF32 restoration. It does not physically exhaust HBM. The isolated diagnostic predates the reduced WebSocket run count and includes one warm-up and three timings per device. [Probe results](results/dac-check.json).

```bash
export AVATAR_AUDIO=/media/avatar_example_audio.wav
python "$EVIDENCE/scripts/check_dac.py"
python -m pytest -p no:cacheprovider -o addopts= -q --disable-warnings --tb=short \
  tests/diffusion/models/vidu_s3/test_pipeline.py -k 'avatar_audio_vae or dac or avatar_acceleration'
```

[New regressions on the previous head](results/before-oom-tests.txt) · [Targeted results on the candidate](results/targeted.txt) · [Full pipeline on main](results/base-pipeline.txt) · [Full pipeline on the candidate](results/head-pipeline.txt).

The previous-head reproduction used `c1bdc14c` with only the new tests applied. For the full file, both revisions on 950DT fail the same unified-attention assertion because native NPU attention leaves `_attention` unset. No attention implementation or assertion changed in this PR.

