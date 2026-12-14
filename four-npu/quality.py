from pathlib import Path
import json
import re
import csv
import subprocess
import hashlib
import statistics as st

FF = "ffmpeg"


def command(*a):
    return subprocess.run(
        [FF, "-nostdin", "-xerror", "-hide_banner", "-nostats", *a],
        capture_output=True,
        check=True,
    )


def meta(p):
    a = command(
        "-i", str(p), "-vf", "showinfo", "-af", "ashowinfo", "-f", "null", "-"
    ).stderr.decode()
    v = re.findall(
        r"Parsed_showinfo.*? n:\s*(\d+) pts:\s*(\d+) pts_time:(\S+)\s+duration:\s*(\d+) duration_time:(\S+)",
        a,
    )
    s = re.findall(
        r"Parsed_ashowinfo.*? n:\s*(\d+) pts:\s*(\d+) pts_time:(\S+).*?rate:(\d+) nb_samples:(\d+)",
        a,
    )
    assert v and s and "1344x768" in a and "24 fps" in a and "32000 Hz, stereo" in a
    assert float(v[0][2]) == float(s[0][2]) == 0
    end_audio = (int(s[-1][1]) + int(s[-1][4])) / int(s[-1][3])
    assert abs(end_audio - len(v) / 24) <= 1 / 24
    pcm = command("-v", "error", "-i", str(p), "-vn", "-f", "s16le", "-").stdout
    return dict(
        frames=len(v),
        fps=24,
        audio_rate=int(s[-1][3]),
        end_offset_ms=round((len(v) / 24 - end_audio) * 1000, 4),
        pcm_sha256=hashlib.sha256(pcm).hexdigest(),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    )


rows = list(csv.DictReader(open("timings.csv")))
out = {}
for label in ["sail1", "cycle", "cook"]:
    left, right = [Path(m, label + ".mp4") for m in ("base", "vae")]
    a, b = map(meta, (left, right))
    assert a["frames"] == b["frames"]
    for mode, probe in [("base", a), ("vae", b)]:
        row = next(r for r in rows if r["case"] == label and r["mode"] == mode)
        assert probe["sha256"] == row["sha256"]
        probe["id"] = row["id"]
    log = command(
        "-i",
        str(left),
        "-i",
        str(right),
        "-filter_complex",
        "[0:v]split[a][b];[1:v]split[c][d];[a][c]ssim;[b][d]psnr",
        "-an",
        "-f",
        "null",
        "-",
    ).stderr.decode()
    psnr = float(re.search(r"average:([\d.]+)", log)[1])
    ssim = float(re.search(r"All:([\d.]+)", log)[1])
    out[label] = dict(
        base=a,
        vae=b,
        psnr=psnr,
        ssim=ssim,
        pcm_equal=a["pcm_sha256"] == b["pcm_sha256"],
    )
    print(
        label,
        a["frames"],
        a["end_offset_ms"],
        b["end_offset_ms"],
        psnr,
        ssim,
        out[label]["pcm_equal"],
    )
Path("quality.json").write_text(json.dumps(out, indent=2) + "\n")
for k in [
    "video_vae_s",
    "e2e_s",
    "dit_max_rank_s",
    "audio_vae_s",
    "video_plus_writer_s",
    "prompt_s",
    "peak_rank0_mib",
]:
    a, b = (
        [float(r[k]) for r in rows if r["case"].startswith("sail") and r["mode"] == m]
        for m in ("base", "vae")
    )
    print(
        k,
        *[
            round(x, 6)
            for x in (
                min(a),
                st.median(a),
                max(a),
                min(b),
                st.median(b),
                max(b),
                100 * (1 - st.median(b) / st.median(a)),
            )
        ],
    )
