# MiniMax H3 video VAE on four Ascend 950DT devices

Compare the production package at `6b1b94eb996eac774b117a457399ded1637be0fa` (separate) and `ada18cd551b48cad660a9836e5a7f833206de9b4` (fused). The two source directories came from the candidate archive with the exact reverse diff of `vllm_omni/` applied to create the base directory. Only the VAE code changes at runtime. The two servers ran successively on the same devices. An isolated process ran each server, with the base first. The timings include pipeline profiling and synchronous HTTP delivery.

## Reproduction

Use the same native MiniMax H3 FL2VA weights and the four-step FlashGen adapter on both revisions. The environment used CANN 9.3.0, PyTorch 2.13.0+cpu with TorchNPU 2.13.0.post1, cann_ops_nn 1.0.1, MindIE-SD 3.3.4, vLLM 0.35.0+empty and vLLM-Ascend 0.30.0.post2.dev232+ge1ee54b6c. The installed Omni version metadata differed from the source checkout. The launcher checked source import paths before starting each service.

Run the following on each revision with four exclusively reserved NPUs, a free local port and the Ascend environment loaded. The example uses local paths that should point at the same weights. `reproduce.py` contains the serving arguments and client requests extracted from the benchmark. It omits host-specific deployment, device allocation and service lifecycle management.

```bash
export H3_MODEL=/path/to/MiniMax-H3
export H3_LORA=/path/to/minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
export H3_PORT=30000
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_ALGO=allgather:mesh
export MINDIE_SD_FA_TYPE=ascend_laser_attention VLLM_OMNI_MINIMAX_H3_DISABLED_AUDIO_TCONV_CONV1D=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python reproduce.py serve
```

From another shell with the same variables, run `python reproduce.py base-run` for the first service. Stop the service, start the candidate and run `python reproduce.py vae-run`. Both requests use online MXFP8 for the transformer and video VAE with `video_vae_fused_ops=true`. This keeps the existing VAE fusions enabled on both sides.

## How to read the records

- The `cold` and `warmup` rows are excluded. Compare the five `sail` rows in each arm. The cycling and cooking rows are single examples for paired quality comparisons.
- `timings.csv` contains request IDs, SHA-256 hashes, stage times and peak memory. HTTP wall time covers the MP4 download. The video VAE metric uses `MiniMaxH3Pipeline.video_vae.decode_chunks` in the response, excluding the timed MP4 writer. It includes residency transitions and synchronization. `dit_max_rank_s` uses the slowest of the four profiled ranks. Peak memory is the response's peak reserved MiB on rank 0. Medians and maxima are computed separately per metric.
- The `base/` and `vae/` folders contain full-resolution first measurements for all three prompts. Run `python quality.py` here with FFmpeg on PATH to verify original hashes, decode the paired videos, compare 16-bit PCM and recompute full-resolution YUV PSNR and SSIM. The side-by-side MP4s show separate execution on the left and fusion on the right.
