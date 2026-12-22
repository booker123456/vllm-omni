# PR #12716 · Vidu S3 Pro on Ascend 950DT

Measured source [35e1dcfb](https://github.com/booker123456/vllm-omni/commit/35e1dcfb5408b8b58f5077e49fce5eb7f3e85f92). This branch holds review evidence only. No checkpoint files are included.

## Verify or rerun the layer comparison

From this directory run `shasum -a 256 -c SHA256SUMS` and `python3 verify.py` (Python 3.10+). Compare with sample_metrics.txt. Each little-endian .bf16 file contains the first 16 contiguous rows of the gathered output (16 × 4,096 BF16 elements). Sample metrics differ from the full-output metrics in measurements.jsonl. The latter contains environment identifiers, input and router hashes, full activations' SHA-256 and error metrics, then 12 five-call batch times per configuration in ms/call, reduced by max over ranks. bf16/mx denote native TP, _sd denotes fused TP and _ep denotes fused static EP. The final repeat of mx_sd at 4,128 tokens did not reproduce the initial hash.

To produce full outputs in a **separate writable copy** of this evidence directory, run from the source checkout with four visible A5 devices and the Avatar Pro BF16 checkpoint. Use the [950DT setup](https://github.com/booker123456/vllm-omni/blob/35e1dcfb5408b8b58f5077e49fce5eb7f3e85f92/recipes/GensPI/Vidu-S3-NPU-950DT.md), PyTorch 2.13.0, torch-npu 2.13.0.post1, vLLM 0.35.0 and MindIE-SD with [non-gated GELU](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108). The first three records identify the runtime and hash the checkpoint configuration and installed MindIE-SD API source file. Full tensors replace sample files next to the script. The script checks that the Vidu module is loaded from the current checkout.

```bash
export VIDU_BF16="$MODEL/avatar-pro/backbone/bf16"
export PYTHONPATH="$PWD:$PYTHONPATH" HCCL_DETERMINISTIC=strict HCCL_ALGO=allgather:mesh OMP_NUM_THREADS=2
python -m torch.distributed.run --nproc_per_node=4 "$COPY/bench_ep.py" fused
```

## Serving

The two previews retain all 241 frames at 24 fps and the audio track. They are H.264 playback copies scaled to 384 × 688. The RGB hashes, shape, statistics and audio sample counts in serving.json refer to the full 768 × 1376 outputs. Each configuration ran once, including cold startup. Wall times include client work and cannot establish model throughput or speedup.

Run the server with each deployment YAML in turn. Set MODEL to Vidu-S3 and ASSETS to the directory containing the official Avatar example image and audio.

```bash
export CONFIG="$COPY/bf16_ep.yaml"  # or mx2_ep.yaml for online MXFP8
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 19883 --served-model-name vidu-s3 --deploy-config "$CONFIG" --allowed-local-media-path "$ASSETS" --stage-init-timeout 1200 --init-timeout 1300
```

In a second terminal run the example from the same checkout.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 19883 --model vidu-s3 --no-helios-distilled-preset --fps 24 \
  --num-frames 241 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params "{\"image_path\":\"$ASSETS/avatar_example_image.png\",\"audio_path\":\"$ASSETS/avatar_example_audio.wav\",\"backbone_resolution\":\"512\"}" \
  --output avatar.mp4
```
