"""Check playback copies and request records from the Vidu S3 two-request smoke test."""

import hashlib
import json
from pathlib import Path

import av

root = Path(__file__).parent
data = json.loads((root / "serving.json").read_text())
assert data["ready_count"] == 1 and data["source_loaded"] and data["released"]
assert hashlib.sha256((root / "mx_ep4.yaml").read_bytes()).hexdigest() == data["config_hash"]
assert len(data["requests"]) == 2
assert len({r["sessions"][0] for r in data["requests"]}) == 2
for r in data["requests"]:
    assert r["done"] and r["count"] == 241 and r["black"] == 0
    assert r["shape"] == [1376, 768, 3] and r["fps"] == 24 and r["min_std"] > 0
    assert r["chunk_count"] == 20
    assert abs(r["audio_samples"] / r["audio_rate"] - r["count"] / r["fps"]) < 1 / r["fps"]
    preview = root / (r["request"] + ".mp4")
    assert r["preview_sha256"] == hashlib.sha256(preview.read_bytes()).hexdigest()
    with av.open(str(preview)) as media:
        video = media.streams.video[0]
        assert (video.codec_context.width, video.codec_context.height, video.average_rate) == (192, 344, 24)
        count = sum(1 for _ in media.decode(video=0))
    with av.open(str(preview)) as media:
        samples = sum(frame.samples for frame in media.decode(audio=0))
        assert count == r["count"] and samples == r["audio_samples"]
        print(r["request"], count, "frames,", samples, "decoded audio samples")
