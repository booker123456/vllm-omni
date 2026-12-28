# Vidu S3 Avatar Pro on Ascend 950DT

[Source 0273b18085e3e3254e2e05df98055d62dde09537](https://github.com/booker123456/vllm-omni/commit/0273b18085e3e3254e2e05df98055d62dde09537) · [PR #12716](https://github.com/vllm-project/vllm-omni/pull/12716)

This smoke test exercises the production checkpoint loader and two sequential WebSocket requests to a single server. It uses the released Avatar Pro BF16 backbone with online MXFP8, the INT8 refiner, MindIE-SD with exact GELU, static EP4 experts and TP4 attention. There is no Vidu weight prepacking option in this revision. Both requests use the official Avatar example image and audio, 24 fps, 241 frames, 768 × 1376 pixels, backbone resolution 512 and seed 42.

The two MP4 files are playback copies, resized to 192 × 344 with the original audio track. The RGB hashes, frame statistics, audio lengths and per-chunk logs in `serving.json` refer to the full outputs. They are from two different request IDs (stored as SHA-256 hashes) on one server, with one startup. Client wall times include WebSocket transfer, decode and remux. These requests test session reuse and output integrity. They do not establish a speedup, bitwise parity, perceptual quality or lip synchronization.

## Verify

Run `sha256sum -c SHA256SUMS` and `python verify.py` with PyAV installed. The script checks both preview files, the deployment configuration and the recorded full-resolution statistics. Full-resolution RGB hashes may differ on a rerun.

## Reproduce

Use the [950DT setup](https://github.com/booker123456/vllm-omni/blob/0273b18085e3e3254e2e05df98055d62dde09537/recipes/GensPI/Vidu-S3-NPU-950DT.md) with 4 × Ascend 950DT, driver 25.6.rc3.1, PyTorch 2.13.0, torch-npu 2.13.0.post1, vLLM 0.35.0 and [MindIE-SD with non-gated GELU](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108). Set `MODEL` to the Vidu-S3 snapshot, `ASSETS` to the directory containing the official Avatar samples, and `EVIDENCE` to this directory. Start the following server once from the source checkout.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=2 HCCL_DETERMINISTIC=strict HCCL_ALGO=allgather:mesh
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 19761 --served-model-name vidu-s3 \
    --deploy-config "$EVIDENCE/mx_ep4.yaml" --allowed-local-media-path "$ASSETS" \
    --stage-init-timeout 1200 --init-timeout 1300
```

From a second terminal in the same checkout, run both requests without restarting the server.

```bash
for n in first second; do
  python examples/online_serving/streaming_video_generation/streaming_video_client.py \
    --host 127.0.0.1 --port 19761 --model vidu-s3 --no-helios-distilled-preset --fps 24 \
    --num-frames 241 --width 768 --height 1376 --seed 42 \
    --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
    --extra-params "{\"image_path\":\"$ASSETS/avatar_example_image.png\",\"audio_path\":\"$ASSETS/avatar_example_audio.wav\",\"backbone_resolution\":\"512\"}" \
    --output "rerun-$n.mp4"
done
```
