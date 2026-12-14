"""Replay one recorded request with the official Vidu S3 client."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "variant", choices=["avatar-mini", "avatar-pro", "editing-mini", "editing-pro"]
)
parser.add_argument("media", type=Path)
parser.add_argument("port", type=int)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path")
folder = Path(__file__).resolve().parent / "recordings" / args.variant
req = json.loads(
    (folder / "stream.txt")
    .read_text()
    .splitlines()[0]
    .removeprefix("Sent session.start: ")
)
extra = req["extra_params"]
media = args.media.resolve(strict=True)
for key, value in extra.items():
    if key.endswith("_path"):
        extra[key] = str(media / Path(value).name)
    elif key.endswith("_paths"):
        extra[key] = [str(media / Path(item).name) for item in value]
subprocess.run(
    [
        sys.executable,
        "examples/online_serving/streaming_video_generation/streaming_video_client.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model",
        req["model"],
        "--no-helios-distilled-preset",
        "--fps",
        str(req["fps"]),
        "--num-frames",
        str(req["num_frames"]),
        "--width",
        str(req["width"]),
        "--height",
        str(req["height"]),
        "--seed",
        str(req["seed"]),
        "--prompt",
        req["prompt"],
        "--extra-params",
        json.dumps(extra),
        "--output",
        str(args.output),
    ],
    check=True,
)
