"""Verify the delivered recordings, first-request hashes and raw timings."""

import csv
import hashlib
from pathlib import Path

import av
import numpy as np

root = Path(__file__).resolve().parents[1]
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name


def read_csv(key):
    with (root / "results" / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


chunks = read_csv("chunks")
requests = read_csv("requests")
quality = read_csv("quality")
assert len(requests) == 8 and len(chunks) == 168 and len(quality) == 4
for req in requests:
    records = [
        c for c in chunks if all(c[k] == req[k] for k in ("avatar", "dac", "request"))
    ]
    assert len(records) == 21 and records[-1]["kind"] == "trailer"
    assert [int(c["frames"]) for c in records[:-1]] == [13] + [12] * 19
    assert float(records[0]["total_s"]) == float(req["first_s"])
    assert float(records[-2]["total_s"]) == float(req["last_media_s"])
    assert float(req["session_done_s"]) >= float(req["last_media_s"])
for s in read_csv("summary"):
    group = [
        r
        for r in requests
        if r["avatar"] == s["avatar"]
        and r["dac"] == s["dac"]
        and r["warmup"] == "False"
    ]
    assert len(group) == 1
    for key in (
        "first_s",
        "last_media_s",
        "session_done_s",
        "whole_fps",
        "post_first_fps",
    ):
        assert float(group[0][key]) == float(s[key])
for row in quality:
    if row["request"] != "1":
        continue
    path = root / "videos" / (row["avatar"] + "-" + row["dac"] + ".mp4")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        assert (v.codec_context.width, v.codec_context.height, v.average_rate) == (
            768,
            1376,
            24,
        )
        frames = [
            float(f.time)
            for f in c.decode(video=0)
            if np.mean(f.to_ndarray(format="gray")) >= 5
        ]
        assert len(frames) == 241
    with av.open(str(path)) as c:
        assert c.streams.audio[0].codec_context.sample_rate == 48000
        audio = [(float(f.time), f.samples) for f in c.decode(audio=0)]
        assert sum(n for _, n in audio) == int(row["audio_samples"])
        skew = 1000 * (audio[-1][0] + audio[-1][1] / 48000 - frames[-1] - 1 / 24)
        assert abs(skew - float(row["end_delta_ms"])) < 0.02
    print(
        path.name, len(frames), "frames", round(skew, 3), "ms audio minus video at end"
    )
