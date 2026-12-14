# Eight-NPU T2VA comparison

Historical measurement at `ceea62b89ad24c878e1e06ba42ca026ab8e75d02` on eight Ascend 950PR devices. The two original first-round MP4s are the baseline and the video VAE arm, both with DiT fusion disabled. See paired.csv for the interleaved measurements and original hashes. Each arm had two warmups and five measured requests. The workload used MiniMax H3 FL2VA with FlashGen merged offline, four denoising steps, seed 1101, 1344 × 768, 24 fps and 362 frames.

The side-by-side preview has the baseline on the left and fused VAE on the right. The stereo AAC track comes from the baseline. Metrics were computed on the originals. Decoded stereo PCM matched, video PSNR was 47.09 dB and SSIM was 0.985336. The videos are not pixel-identical.
