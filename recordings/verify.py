"""Verify the four Vidu S3 playback files and sanitized streaming traces with PyAV."""

import hashlib
import json
import re
from pathlib import Path

import av
import numpy as np

root = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_case(name):
    folder = root / name
    path = folder / "output.mp4"
    log = (folder / "stream.txt").read_text().splitlines()
    request = json.loads(log[0].removeprefix("Sent session.start: "))
    done = json.loads(log[-1].removeprefix("Session complete: "))
    chunks = [line for line in log if line.startswith("[chunk ")]
    assert request["type"] == "session.start" and request["seed"] == 42
    assert str(request["extra_params"]["backbone_resolution"]) == "512"
    assert done["type"] == "session.done" and done["stopped"] is False
    assert done["chunks"] == len(chunks) and len(chunks) > 1
    assert "kind=trailer" in chunks[-1]
    assert [int(re.search(r"chunk (\d+)", line)[1]) for line in chunks] == list(
        range(1, len(chunks) + 1)
    )
    task, size = name.split("-")
    frames, times, luminance = [], [], []
    rgb = hashlib.sha256()
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        dims = stream.codec_context.width, stream.codec_context.height
        assert dims == (request["width"], request["height"])
        assert dims == ((768, 1376) if task == "avatar" else (832, 1248))
        assert (
            stream.codec_context.name == "h264"
            and stream.average_rate == request["fps"] == 24
        )
        for frame in c.decode(video=0):
            times.append(float(frame.pts * frame.time_base))
            data = frame.to_ndarray(format="rgb24").tobytes()
            frames.append(digest(data))
            rgb.update(data)
            luminance.append(float(frame.to_ndarray(format="gray").mean()))
        assert len(frames) == len(set(frames)) == request["num_frames"] == 37
        assert min(luminance) >= 1.0
        assert all(abs(t - i / 24) < 0.001 for i, t in enumerate(times))
    end = times[-1] + 1 / 24
    audio = None
    with av.open(str(path)) as c:
        assert len(c.streams.audio) == int(task == "avatar")
        if task == "avatar":
            a = c.streams.audio[0]
            assert (
                a.codec_context.name == "aac" and a.codec_context.sample_rate == 48000
            )
            blocks = list(c.decode(audio=0))
            samples = sum(f.samples for f in blocks)
            start = float(blocks[0].pts * blocks[0].time_base)
            pcm = np.concatenate([f.to_ndarray() for f in blocks], axis=-1)
            assert np.isfinite(pcm).all() and np.max(np.abs(pcm)) > 0
            assert abs(start - times[0]) < 0.001
            delta = start + samples / 48000 - end
            assert abs(delta) < 1 / 24
            audio = dict(
                codec="aac",
                sample_rate_hz=48000,
                decoded_samples=samples,
                start_seconds=start,
                decoded_end_minus_video_ms=round(delta * 1000, 3),
                decoded_pcm_sha256=digest(pcm.tobytes()),
            )
    return dict(
        sha256=digest(path.read_bytes()),
        decoded_rgb_sha256=rgb.hexdigest(),
        trace_sha256=digest((folder / "stream.txt").read_bytes()),
        devices=1 if size == "mini" else 4,
        backbone="INT8" if size == "mini" else "W4A8",
        refiner="INT8",
        width=dims[0],
        height=dims[1],
        codec="h264",
        fps=24,
        frames=len(frames),
        distinct_frames=len(set(frames)),
        minimum_frame_mean_gray=round(min(luminance), 3),
        video_start_seconds=times[0],
        video_duration_seconds=round(end, 6),
        stream_messages=len(chunks),
        terminal_event=done["type"],
        stopped=done["stopped"],
        audio=audio,
    )


if __name__ == "__main__":
    expected = json.loads((root / "results.json").read_text())
    for case, record in expected["outputs"].items():
        actual = inspect_case(case)
        assert actual == record, (case, actual, record)
        print(case, "verified")
