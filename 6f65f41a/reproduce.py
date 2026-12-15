#!/usr/bin/env python3
"""Run once per revision in an Ascend environment, with the same checkpoint and adapter."""

import json
import os
import subprocess
import sys
from pathlib import Path

MODEL = os.environ["H3_MODEL"]
ADAPTER = os.environ["H3_LORA"]
port = int(os.environ.get("H3_PORT", "30000"))
CYCLIST = "A cyclist splashes through a shallow puddle on a rainy city street at dusk. The camera tracks beside the bicycle. Hear rain and the splash."
COOK = "A close-up of a cook chopping a red bell pepper on a wooden cutting board in a sunlit kitchen. Hear the rhythmic taps of the knife."
SAIL = "A red sailboat crosses a calm blue lake at sunrise, with gentle water sounds."
CASES = [
    (label, SAIL, 1101, 5)
    for label in (
        "cold",
        "warmup",
        "sail1",
        "sail2",
        "sail3",
        "sail4",
        "sail5",
        "sail6",
        "sail7",
        "sail8",
        "sail9",
        "sail10",
    )
]
CASES += [("cycle", CYCLIST, 1102, 5), ("cook", COOK, 1103, 5)]
RF = dict(
    backend="RAINFUSION_ATTN",
    block_sparse=dict(
        sparse_type="rf_v3",
        bsa_backend="eagle",
        precision="mix",
        sparsity=0.8,
        start_step=0,
        parallel=dict(quantized_comm=False),
    ),
)

if sys.argv[1] == "serve":
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--omni",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--task-type",
        "fl2va",
        "--num-gpus",
        "4",
        "--usp",
        "4",
        "--ring",
        "1",
        "--text-encoder-tp-size",
        "4",
        "--vae-parallel-mode",
        "tile",
        "--vae-use-tiling",
        "--vae-patch-parallel-size",
        "4",
        "--lora-backend",
        "peft",
        "--lora-path",
        ADAPTER,
        "--lora-scale",
        "1.0",
        "--lora-application",
        "runtime",
        "--additional-config",
        '{"video_vae_fused_ops":true}',
        "--enable-diffusion-pipeline-profiler",
        "--diffusion-quantization-config",
        '{"transformer":{"method":"mxfp8"},"video_vae":{"method":"mxfp8"}}',
        "--diffusion-attention-config",
        json.dumps({"default": RF}),
    ]
    os.execvp(cmd[0], cmd)

dest = Path(sys.argv[1])
dest.mkdir()
for label, prompt, seed, duration in CASES:
    params = dict(
        prompt=prompt,
        width="1344",
        height="768",
        aspect_ratio="16:9",
        fps="24",
        num_inference_steps="4",
        seed=str(seed),
        flow_shift="12",
        audio_flow_shift="3.0",
        return_stage_metrics="true",
        extra_params=json.dumps(
            dict(
                task="t2va",
                duration=duration,
                preencode_mp4=True,
                aspect_ratio="16:9",
                audio_flow_shift=3.0,
                flow_shift=12.0,
            )
        ),
    )
    if ADAPTER:
        params["lora"] = json.dumps(
            dict(name="h3-flashgen-v1.0", path=ADAPTER, scale=1.0)
        )

    (dest / (label + ".json")).write_text(json.dumps(params, indent=2))
    cmd = [
        "curl",
        "--noproxy",
        "*",
        "-sS",
        "--max-time",
        "360",
        "-D",
        str(dest / (label + ".headers")),
        "-o",
        str(dest / (label + ".mp4")),
        "-w",
        "%{http_code} %{time_total} %{time_starttransfer}",
        f"http://127.0.0.1:{port}/v1/videos/sync",
    ]
    for k, v in params.items():
        cmd += ["--form-string", k + "=" + v]
    result = subprocess.check_output(cmd, text=True)
    print(label, result, flush=True)
    if not result.startswith("200 "):
        raise RuntimeError(result)
