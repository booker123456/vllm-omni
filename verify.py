"""Recompute metrics on raw BF16 pairs using Python 3.10+ without dependencies."""

from pathlib import Path
import hashlib, json, math, struct, sys
from array import array

root = Path(__file__).resolve().parent
rows = [
    json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()
]
floats = [struct.unpack(">f", struct.pack(">I", i << 16))[0] for i in range(65536)]


def tensor(name):
    data = (root / name).read_bytes()
    raw = array("H", data)
    if sys.byteorder != "little":
        raw.byteswap()
    assert len(raw) % 4096 == 0 and all(math.isfinite(floats[x]) for x in raw)
    print(name, len(raw) // 4096, "tokens", hashlib.sha256(data).hexdigest())
    return raw


def metrics(a, b):
    assert len(a) == len(b)
    aa = bb = ab = d2 = maximum = changed = 0
    for i, j in zip(a, b):
        x, y = floats[i], floats[j]
        aa += x * x
        bb += y * y
        ab += x * y
        d2 += (x - y) ** 2
        maximum = max(maximum, abs(x - y))
        changed += i != j
    return dict(
        changed=changed,
        total=len(a),
        cosine=ab / math.sqrt(aa * bb),
        relative_l2=math.sqrt(d2 / aa),
        max_abs=maximum,
    )


if __name__ == "__main__":
    import statistics

    for n in (4128, 16512):
        for mode in ("bf16", "mx"):
            medians = {}
            for suffix in ("", "_sd", "_ep"):
                key = mode + suffix
                sample = next(
                    r
                    for r in rows
                    if r.get("tokens") == n and r.get("mode") == key and "times_ms" in r
                )
                assert len(sample["times_ms"]) == 12
                medians[key] = statistics.median(sample["times_ms"])
                assert math.isclose(medians[key], sample["median_ms"])
                print(
                    n,
                    key,
                    medians[key],
                    "ms",
                    round(100 * (1 - medians[key] / medians[mode]), 2),
                    "% reduction vs native",
                )
            a = tensor(f"{n}-{mode}.bf16")
            for suffix in ("_sd", "_ep"):
                b = tensor(f"{n}-{mode}{suffix}.bf16")
                print(mode, mode + suffix, metrics(a, b))
