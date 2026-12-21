# Vidu S3 online MXFP8 on Ascend 950DT

Validation for [vllm-omni #12043](https://github.com/vllm-project/vllm-omni/pull/12043). All configurations use [5c13f085](https://github.com/booker123456/vllm-omni/commit/5c13f085146ee8f1694060781d724a19bf1a9bd8), with the native expert backend. No FusedMoE or EP4 changes from #12716 are included. The activation samples below and the serving videos are separate experiments.

## Quick verification

Download this evidence commit, unpack it and run the following from its root.

```bash
shasum -a 256 -c SHA256SUMS
python3 verify.py
```

Python 3.10+ suffices for [verify.py](verify.py). [Expected output](sample_metrics.txt) includes the timing distribution for each component and the discrepancy for each activation **sample**.

- [MoE records](moe.jsonl) contain input, route and output fingerprints, individual measurements and full-output metrics. Each headerless little-endian `.bf16` file holds the first 16 rows of 4,096 entries from the pre-timing output, gathered in rank order. Compare BF16 and MXFP8 at fixed sequence length. The seed is reset for each shape, so the prefixes may coincide.
- [Refiner rank 0](refstats0.jsonl), [rank 1](refstats1.jsonl), [rank 2](refstats2.jsonl) and [rank 3](refstats3.jsonl) include the timings and allocation records. Each `.f32` sample contains the first 65,536 contiguous little-endian FP32 entries from the rank-zero concatenated latents of the first timed forward. [Complete latent hashes](full_refiner_sha256.txt) identify the 1,981,440-element tensors before slicing. The restored BF16 reference is derived from the same released W8A8 weights as the native INT8 and online MXFP8 cases.
- The comparison counts different element bit patterns. Relative L2 is the difference norm divided by the reference norm. Cosine uses the normalized dot product. Peak absolute error is in output units. Full-tensor metrics in the PR use all entries. Recreate the full outputs using the benchmark scripts below.

## Component reproduction

Use four Ascend 950DT devices, the [Vidu S3](https://modelscope.cn/models/GensPI/Vidu-S3) checkpoint, vLLM 0.35.0+empty, torch 2.13.0+cpu and torch-npu 2.13.0.post1. From the 5c13f085 checkout, with these scripts in a separate writable folder, run the following.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=2
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict
export VIDU_ROOT=/path/to/Vidu-S3
export VIDU_BF16="$VIDU_ROOT/avatar-pro/backbone/bf16"
export RESULT_DIR="$(mktemp -d)"
export RUN="$RESULT_DIR/refstats"
export EVIDENCE=/path/to/unpacked-evidence
python -m torch.distributed.run --nproc_per_node=4 "$EVIDENCE/bench_moe.py"
python -m torch.distributed.run --nproc_per_node=4 "$EVIDENCE/quant_order.py"
python -m torch.distributed.run --nproc_per_node=4 "$EVIDENCE/ref.py" avatar:bf16:2:5 avatar:int8:1:4 avatar:mx:2:5
```

The MoE measurement covers one Avatar Pro layer, including gather, top-8 routing and reduce-scatter. It excludes loading, conversion and the validation gather. The Refiner timing sums the three consecutive calls for one sample, with the slowest rank selected before computing the median. Check the scripts for the seed and input generation.

[FC1 order measurements](quant_order.jsonl) compare the native MXFP8 layer with an experimental variant of the same layer. The [benchmark](quant_order.py) moves activation quantization before the local top-8 token expansion, after sequence gathering. It gathers FP8 values and per-token scales by indexing their byte views. The script checks full output bits, hashes and repeatability using the same timing protocol as the precision comparison. The prototype exists only in this script.

## Serving reproduction

Start a fresh Avatar Pro server per row using the [950DT recipe](https://github.com/booker123456/vllm-omni/blob/5c13f085146ee8f1694060781d724a19bf1a9bd8/recipes/GensPI/Vidu-S3-NPU-950DT.md#start-the-server). Use the same four visible devices, HCCL settings and the [official input assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets).

| Deployment | Backbone | Refiner | Output | Session |
|---|---|---|---|---|
| [bi.yaml](bi.yaml) | BF16 | INT8 | [MP4](bi.mp4) | [Trace](bi_trace.json) |
| [mi.yaml](mi.yaml) | MXFP8 | INT8 | [MP4](mi.mp4) | [Trace](mi_trace.json) |
| [bm.yaml](bm.yaml) | BF16 | MXFP8 | [MP4](bm.mp4) | [Trace](bm_trace.json) |
| [mm.yaml](mm.yaml) | MXFP8 | MXFP8 | [MP4](mm.mp4) | [Trace](mm_trace.json) |

```bash
vllm serve "$VIDU_ROOT" --omni --host 127.0.0.1 --port 8000 \
  --served-model-name vidu-s3 --deploy-config "$EVIDENCE/bi.yaml" \
  --allowed-local-media-path /media --stage-init-timeout 1200 --init-timeout 1300
```

Send one cold request to each server. Adjust the local port and media directory as needed. The measurements used a reserved local port.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset --fps 24 --num-frames 37 \
  --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png","audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

Input hashes from the sample directory

```text
4f9c8f416790de5070a9a4d1c0ae0c788445b097316099ad85d6c9ef56b1a81d  avatar_example_audio.wav
7b6e392bfb24a58c0ba01ff1b79ec1a3d94dcb64692231e2cd4f268507319aad  avatar_example_image.png
```

### Decoded video comparison

Run the following on macOS with AVFoundation and Swift. The first pair isolates the backbone switch with the same INT8 refiner. The second isolates the refiner switch with the same BF16 backbone. The last changes both components.

```bash
swiftc -O compare.swift -o compare
for variant in mi bm mm; do ./compare bi.mp4 "$variant.mp4"; done
```

The script checks matching presentation timestamps. PSNR uses the pooled mean squared error for full-range, 8-bit luma. SSIM uses nonoverlapping 8 × 8 windows, population moments, K1 = 0.01 and K2 = 0.03. Results include codec effects. Per-video audio checks cover decoding, amplitude and end timestamps. These measurements cannot establish lip sync or perceptual equivalence.

Client wall time includes launching the client and remuxing. First media time uses the client's chunk log. A single cold request per configuration is a deployment smoke test. It cannot establish a steady-state performance improvement.
