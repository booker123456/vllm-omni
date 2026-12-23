"""Verify all offline load traces, video and audio frames, and repeated outputs."""

import csv
import hashlib
import json
import math
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent
JOBS = ("mx_off", "mx_on", "base_off", "base_on")


def decode(path):
    y_hash = hashlib.sha256()
    audio_hash = hashlib.sha256()
    decoded = hashlib.sha256()
    starts, ends = {}, {}
    count = 0
    silent = True
    with av.open(str(path)) as src:
        video, audio = src.streams.video[0], src.streams.audio[0]
        assert video.average_rate == 24 and audio.codec_context.sample_rate == 48000
        for frame in src.decode(video=0, audio=0):
            if isinstance(frame, av.VideoFrame):
                kind, duration = "video", 1 / 24
                plane = frame.to_ndarray(format="yuv420p")
                decoded.update(plane.tobytes())
                y_hash.update(plane[: frame.height].tobytes())
                assert abs(frame.time - count / 24) < 0.001
                count += 1
            else:
                kind, duration = "audio", frame.samples / frame.sample_rate
                pcm = frame.to_ndarray()
                audio_hash.update(pcm.tobytes())
                silent &= not np.any(pcm)
            starts.setdefault(kind, frame.time)
            if kind in ends:
                assert abs(frame.time - ends[kind]) < 0.001
            ends[kind] = frame.time + duration
        assert not silent
        result = dict(
            frames=count,
            fps=float(video.average_rate),
            width=video.codec_context.width,
            height=video.codec_context.height,
            starts=starts,
            ends=ends,
            y=y_hash.hexdigest(),
            decoded_yuv=decoded.hexdigest(),
            audio=audio_hash.hexdigest(),
            end_delta=ends["video"] - ends["audio"],
        )
    return result


def frames(path):
    with av.open(str(path)) as video:
        for f in video.decode(video=0):
            y = f.to_ndarray(format="yuv420p")[: f.height].astype("f")
            yield np.clip(np.rint((y - 16) * (255 / 219)), 0, 255).reshape(
                f.height // 8, 8, f.width // 8, 8
            )


def compare(a, b, output=None):
    errors, scores = [], []

    def avg(x):
        return x.mean(axis=(1, 3), dtype="d")

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for x, y in zip(frames(a), frames(b), strict=True):
        u, v = avg(x), avg(y)
        errors.append(float(((x - y) ** 2).mean(dtype="d")))
        scores.append(
            float(
                (
                    (2 * u * v + c1)
                    * (2 * (avg(x * y) - u * v) + c2)
                    / (
                        (u**2 + v**2 + c1)
                        * (avg(x * x) + avg(y * y) - u * u - v * v + c2)
                    )
                ).mean()
            )
        )
    if output:
        with output.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["frame", "t_s", "mse_y", "psnr_y_db", "ssim_y"])
            for i, (err, score) in enumerate(zip(errors, scores, strict=True)):
                writer.writerow(
                    [
                        i,
                        i / 24,
                        err,
                        10 * math.log10(65025 / err) if err else "identical",
                        score,
                    ]
                )
    mse = sum(errors) / len(errors)
    return dict(
        frames=len(errors),
        psnr_y=10 * math.log10(65025 / mse) if mse else "identical",
        ssim_y=sum(scores) / len(scores),
    )


def main():
    records, videos, by_hash, media = [], {}, {}, {}
    for job in JOBS:
        folder = ROOT / job
        ranks = [
            [
                json.loads(line)
                for line in (folder / f"{rank}.jsonl").read_text().splitlines()
            ]
            for rank in range(4)
        ]
        assert all(len(data) == 3 for data in ranks)
        for i, rows in enumerate(zip(*ranks, strict=True), 1):
            first = rows[0]
            assert all(
                r["job"] == job and r["rank"] == n and r["index"] == i
                for n, r in enumerate(rows)
            )
            load = i == 1 or job.endswith("off")
            convert = job.startswith("mx") and load
            for r in rows:
                assert r["resident"] == (
                    ["backbone", "refiner", "vae"] if job.endswith("on") else []
                )
                assert (
                    r.get("backbone_calls", 0) == r.get("refiner_calls", 0) == int(load)
                )
                assert r.get("refiner_convert_calls", 0) == int(convert)
                assert (r["dense"], r["grouped"]) == ((481, 56) if convert else (0, 0))
            sig = first["sha256"]
            file = folder / f"{i}.mp4"
            if file.exists():
                assert hashlib.sha256(file.read_bytes()).hexdigest() == sig
                by_hash[sig] = file
            path = by_hash[sig]
            assert first["size"] == path.stat().st_size
            videos[job, i] = path
            if sig not in media:
                media[sig] = decode(path)
            m = media[sig]
            assert m["frames"] == 241 and m["fps"] == 24
            assert (m["width"], m["height"]) == (768, 1376)
            assert (
                abs(m["starts"]["video"] - m["starts"]["audio"]) < 0.001
                and abs(m["end_delta"]) < 1 / 24
            )
            print(
                job,
                i,
                path.relative_to(ROOT),
                m["frames"],
                m["width"],
                m["height"],
                round(m["end_delta"], 4),
                flush=True,
            )
            row = dict(job=job, request=i, artifact=str(path.relative_to(ROOT)))
            for key in (
                "total",
                "peak_gib",
                "backbone",
                "refiner",
                "refiner_convert",
                "vae",
                "dense",
                "grouped",
            ):
                row[key] = max(r[key] for r in rows)
            records.append(row)
    with (ROOT / "results.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)
    (ROOT / "media.json").write_text(json.dumps(media, indent=2) + "\n")
    reports = {}
    for a, b in [
        ("base_off", "mx_off"),
        ("base_on", "mx_on"),
        ("mx_off", "mx_on"),
        ("base_off", "base_on"),
    ]:
        reports[a + "-" + b] = compare(
            videos[a, 2],
            videos[b, 2],
            ROOT / "frames.csv" if a == "base_off" and b == "mx_off" else None,
        )
    print(reports)
    (ROOT / "compares.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
