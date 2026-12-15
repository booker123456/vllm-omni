"""Regenerate request metrics and the warm comparison from records.jsonl."""

from pathlib import Path
import csv
import json
import statistics

base = "9a6e95f1633b39bacfd3268ec3b145e6b40b3212"
head = "6f65f41aec5b651115dc45eca2069a32f90f3d6c"
modes = ["base", "vae", "fallback"]
rows = []
for line in Path("records.jsonl").read_text().splitlines():
    r = json.loads(line)
    s = r["stages"]
    assert r["http"] == 200 and r["mode"] in modes
    assert r["commit"] == (base if r["mode"] == "base" else head)
    assert len(r["ranks"]) == 4 and max(r["ranks"].values()) == r["dit"]
    assert r["peak_mib"] > 0
    rows.append(
        dict(
            commit=r["commit"],
            mode=r["mode"],
            case=r["label"],
            seed=r["seed"],
            duration=r["duration"],
            id=r["id"],
            e2e_s=r["e2e"],
            ttfb_s=r["ttfb"],
            video_vae_s=s["MiniMaxH3Pipeline.video_vae.decode_chunks"],
            audio_vae_s=s["MiniMaxH3Pipeline.audio_vae.decode_latent"],
            dit_max_rank_s=r["dit"],
            dit_rank0_s=s["MiniMaxH3Pipeline.diffuse"],
            video_plus_writer_s=s["MiniMaxH3Pipeline._decode_video_to_mp4"],
            prompt_s=s["MiniMaxH3Pipeline.encode_prompt"],
            peak_rank0_mib=r["peak_mib"],
            sha256=r["sha256"],
        )
    )
labels = ["cold", "warmup", *[f"sail{i}" for i in range(1, 11)], "cycle", "cook"]
assert len(rows) == len({r["id"] for r in rows}) == len(labels) * len(modes)
for mode in modes:
    arm = [r for r in rows if r["mode"] == mode]
    assert [r["case"] for r in arm] == labels
    assert [r["seed"] for r in arm] == [1101] * 12 + [1102, 1103]
    assert {r["duration"] for r in arm} == {5}
with open("timings.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

print("| Metric | Base | Fused | Forced fallback | Fused vs base |")
print("|---|---:|---:|---:|---:|")
for key, name in [
    ("e2e_s", "HTTP, full download"),
    ("video_vae_s", "Video VAE decode"),
    ("video_plus_writer_s", "Video VAE including MP4 writer"),
    ("dit_max_rank_s", "DiT, slowest rank"),
    ("audio_vae_s", "Audio VAE"),
    ("prompt_s", "Prompt encoding"),
    ("peak_rank0_mib", "Rank 0 reserved MiB, max"),
]:
    samples = [
        [r[key] for r in rows if r["mode"] == m and r["case"].startswith("sail")]
        for m in modes
    ]
    med = list(map(statistics.median, samples))
    if key == "peak_rank0_mib":
        values = [f"{max(v):,.0f}" for v in samples] + ["—"]
    else:
        values = [f"{x:.3f} / {max(v):.3f}" for x, v in zip(med, samples)]
        values += [f"{100 * (med[1] / med[0] - 1):+.2f}%"]
    print("| " + " | ".join([name, *values]) + " |")
print()
for m in modes:
    arm = [r for r in rows if r["mode"] == m]
    print(
        m,
        "first HTTP / VAE, second HTTP",
        arm[0]["e2e_s"],
        arm[0]["video_vae_s"],
        arm[1]["e2e_s"],
    )
    for key in ["video_vae_s", "e2e_s"]:
        v = [r[key] for r in arm if r["case"].startswith("sail")]
        print(key, min(v), statistics.median(v), max(v))
a, b = [[r["sha256"] for r in rows if r["mode"] == m] for m in ["base", "fallback"]]
print("Fallback matches base:", sum(x == y for x, y in zip(a, b)), "/", len(a))
