import itertools
import json
import math
import sys
from hashlib import sha256
from pathlib import Path

import av
import numpy as np


def compare(variant, i):
    videos = [Path(f"ab-{p}-{variant}/run-{i}.mp4") for p in ("cpu", "npu")]
    meta = {}
    for path in videos:
        mode = path.parent.name.split("-")[1]
        with av.open(str(path)) as c:
            v, a = c.streams.video[0], c.streams.audio[0]
            assert v.codec_context.name == "h264" and a.codec_context.name == "aac"
            assert v.average_rate == 24 and (
                v.codec_context.width,
                v.codec_context.height,
            ) == (768, 1376)
            assert a.codec_context.sample_rate == 48000
            af = [(float(f.time), f.samples) for f in c.decode(audio=0)]
            start_a = af[0][0]
            end_a = af[-1][0] + af[-1][1] / 48000
            assert all(
                abs(t + n / 48000 - t2) < 1.1 / 48000
                for (t, n), (t2, _) in zip(af, af[1:])
            )
        with av.open(str(path)) as c:
            vf = [float(f.time) for f in c.decode(video=0)]
            assert len(vf) == 241 and all(
                abs(t - vf[0] - j / 24) < 0.0001 for j, t in enumerate(vf)
            )
        start_v = vf[0]
        end_v = vf[-1] + 1 / 24
        meta[mode] = dict(
            sha256=sha256(path.read_bytes()).hexdigest(),
            frames=len(vf),
            fps=24,
            audio_samples=sum(n for _, n in af),
            video_start=start_v,
            video_end=end_v,
            audio_start=start_a,
            audio_end=end_a,
            start_delta_ms=round((start_a - start_v) * 1000, 3),
            end_delta_ms=round((end_a - end_v) * 1000, 3),
        )
    total = 0
    unique = [set(), set()]
    with av.open(str(videos[0])) as a, av.open(str(videos[1])) as b:
        for x, y in itertools.zip_longest(a.decode(video=0), b.decode(video=0)):
            q = x.to_ndarray(format="rgb24")
            r = y.to_ndarray(format="rgb24")
            unique[0].add(sha256(q.tobytes()).digest())
            unique[1].add(sha256(r.tobytes()).digest())
            delta = q.astype("float32") - r
            total += float(np.sum(delta * delta, dtype=np.float64))
    mse = total / (241 * 768 * 1376 * 3)
    meta["cpu"]["unique_frames"] = len(unique[0])
    meta["npu"]["unique_frames"] = len(unique[1])
    meta["rgb_mse"] = mse
    meta["psnr_db"] = 10 * math.log10(255**2 / mse) if mse else "identical"
    print(
        variant,
        i,
        meta["psnr_db"],
        meta["cpu"]["start_delta_ms"],
        meta["cpu"]["end_delta_ms"],
        flush=True,
    )
    Path(f"quality-{variant}-{i}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    compare(sys.argv[1], int(sys.argv[2]))
