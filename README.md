# Vidu S3 Pro on Ascend 950DT

These are test artifacts for [vllm-omni #12716](https://github.com/vllm-project/vllm-omni/pull/12716) on [f878e0ad](https://github.com/booker123456/vllm-omni/commit/f878e0ad4ebb19cd73b3374c7ce121a079a136d2). Stack base [5c13f085](https://github.com/booker123456/vllm-omni/commit/5c13f085146ee8f1694060781d724a19bf1a9bd8). The test uses the same head for all configurations.

## Inspect the paired MoE activations

Run `python3 verify.py` with Python 3.10 or later. No accelerator or dependencies are required. Compare the printed values with [sample_metrics.txt](sample_metrics.txt). The verifier also recomputes all 12 medians from the 144 individual measurements.

Each `.bf16` file contains the **first 16 complete rows** of the corresponding pre-timing output after gathering all ranks. Read as 16 × 4096 little-endian BF16 values, row-major, without a header. These inputs are synthetic. The file prefix is the token count of the full benchmark. The same random seed gives matching input prefixes for both shapes.

| Filename suffix | Backend and layout |
|---|---|
| bf16 or mx | Native TP4 |
| bf16_sd or mx_sd | MindIE-SD TP4 |
| bf16_ep or mx_ep | MindIE-SD EP4 |

The mx cases use online MXFP8 experts and BF16 outputs. Compare each candidate with native at the same precision. Cosine is the normalized dot product. Relative L2 divides the L2 norm of the difference by that of the native output. Count changed elements by comparing unsigned 16-bit representations.

The [full-tensor metrics](results.csv) cover all tokens. Sample errors use only 65,536 elements per file and can differ from full-tensor errors. [measurements.jsonl](measurements.jsonl) contains the original JSON records including full output fingerprints, per-batch timings and routing checks. The `stable` flag compares one call after timing to the reference taken before timing. The optional `prior_sha` records compare the previous TP4 run on 3fb7b779. The standalone script omits the previous-run file lookup.

## Reproduce full-tensor measurements

Use a separate output directory so the benchmark cannot overwrite downloaded samples. Install MindIE-SD 3.3.4 with the [!1108](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108) implementation at 3f744b89. The test used vLLM 0.35.0+empty, torch 2.13.0+cpu and torch-npu 2.13.0.post1. From the f878e0ad checkout, expose four Ascend 950DT NPUs and run the following.

```bash
export VIDU_BF16=/path/to/Vidu-S3/avatar-pro/backbone/bf16
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=2
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict
out=$(mktemp -d)
cp /path/to/evidence/bench_ep.py "$out/"
python -m torch.distributed.run --nproc_per_node=4 "$out/bench_ep.py"
```

The benchmark loads [Avatar Pro](https://modelscope.cn/models/GensPI/Vidu-S3) layer `vidu_blocks.1.x_mlp` from the first two BF16 shards and reconstructs each EP rank's 64 experts from all four FFN slices. Serving separately exercises the actual checkpoint loader. The activation input is a CPU-generated BF16 normal tensor with seed 42. Checks compare router scores and top-8 IDs, expert dtype and output finiteness. Each mode gets three warmups, then twelve batches of five calls. The order reverses every batch. Each synchronized measurement uses the maximum across ranks divided by five. The validation gather falls outside the timing window.

## Serving


Use the ordinary Avatar Pro server and WebSocket client from the [950DT recipe](https://github.com/booker123456/vllm-omni/blob/f878e0ad4ebb19cd73b3374c7ce121a079a136d2/recipes/GensPI/Vidu-S3-NPU-950DT.md#start-the-server). Pass [bf16_ep.yaml](bf16_ep.yaml) or [mx_ep.yaml](mx_ep.yaml) as the deployment config. Both use the released INT8 refiner. EP online MXFP8 quantizes the routed backbone experts only.

[Official input image and audio](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets) are external to this archive. Use the image and WAV from the same directory. Run the following client against the server listening on local port 8000, with the assets mounted under /media. The run used the same settings on a reserved local port.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset --fps 24 --num-frames 37 \
  --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png","audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

Input SHA-256 values

```text
4f9c8f416790de5070a9a4d1c0ae0c788445b097316099ad85d6c9ef56b1a81d  avatar_example_audio.wav
7b6e392bfb24a58c0ba01ff1b79ec1a3d94dcb64692231e2cd4f268507319aad  avatar_example_image.png
```

[BF16 EP4 output](bf16_ep.mp4) and [session trace excerpts](bf16_ep_trace.txt) cover a single cold request, with three media chunks and a trailer. The output is the client's remuxed MP4. The WAV conditions the generation. The test checks video delivery, frame count and decoding only.

On the first MXFP8 EP4 attempt, rank 1 ran out of NPU memory at `moe_backbone.py:212` while moving the backbone to the device. The 32 MiB allocation failed with 5.43 MiB free out of 91.75 GiB and 32.49 GiB reserved in PyTorch. No video was produced by this attempt. The cause is unconfirmed.

The BF16 video decodes at 24 FPS for 1.542 s (37 frames). The audio decodes to 75,024 samples and has a nonzero peak. The track timestamps both start at zero. Audio ends at 1.563 s, 21.3 ms after the video, within one frame interval. This timing check does not evaluate lip sync.

[Online MXFP8 EP4 output](mx_ep.mp4) and [session trace excerpts](mx_ep_trace.txt) are from a successful retry after reacquiring four devices with the same head, deployment YAML and runtime. Reproduction of the initial memory failure is unresolved. Both generated MP4 files are unmodified client outputs.

### Paired video check

On macOS with Swift and AVFoundation, run these commands from the evidence directory.

```bash
swiftc -O compare.swift -o compare
./compare bf16_ep.mp4 mx_ep.mp4
```

[video_metrics.csv](video_metrics.csv) uses frame-aligned full-range 8-bit luma decoded from both MP4s. PSNR uses the pooled mean squared error and a peak of 255. SSIM averages nonoverlapping 8 × 8 windows with population moments, K1 = 0.01 and K2 = 0.03. Codec and decoder effects are included. This is one pair of video outputs without a native TP4 video baseline. These statistics do not establish perceptual equivalence.
