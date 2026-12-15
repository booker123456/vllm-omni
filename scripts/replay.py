"""Run from a pinned vLLM-Omni checkout against the matching running server."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

request = json.loads((Path(__file__).resolve().parents[1] / "input.json").read_text())
source = Path("examples/online_serving/streaming_video_generation")
client = source / "streaming_video_client.py"
code = client.read_text()
code = code.replace(
    "            started_at = time.perf_counter()\n            last_chunk_at",
    "            last_chunk_at",
)
send = "            async with send_lock:\n                await websocket.send(json.dumps(payload))"
assert code.count(send) == 1
code = code.replace(send, "            started_at = time.perf_counter()\n" + send)
code = code.replace("{total_elapsed:.2f}", "{total_elapsed:.6f}").replace(
    "{chunk_elapsed:.2f}", "{chunk_elapsed:.6f}"
)
done = '                    print(f"Session complete:'
assert code.count(done) == 1
code = code.replace(
    done, '                    print(f"BENCH_DONE {now-started_at:.6f}")\n' + done
)
dest = Path(sys.argv[1])
dest.mkdir()
with tempfile.TemporaryDirectory() as work:
    path = Path(work) / "timed_client.py"
    path.write_text(code)
    (path.parent / "camera_utils.py").write_bytes(
        (source / "camera_utils.py").read_bytes()
    )
    for i in range(2):
        args = [
            sys.executable,
            "-u",
            str(path),
            "--host",
            "127.0.0.1",
            "--port",
            os.environ["PORT"],
            "--model",
            request["model"],
            "--no-helios-distilled-preset",
            "--fps",
            "24",
            "--num-frames",
            "241",
            "--width",
            "768",
            "--height",
            "1376",
            "--seed",
            "42",
            "--prompt",
            request["prompt"],
            "--extra-params",
            json.dumps(request["extra_params"]),
            "--output",
            str(dest / f"run-{i}.mp4"),
        ]
        with (dest / f"run-{i}.log").open("w") as log:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
