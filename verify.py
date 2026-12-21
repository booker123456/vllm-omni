"""Read raw little-endian activation samples and recompute paired metrics."""

from pathlib import Path
import math
import struct
import statistics
import json

root = Path(__file__).resolve().parent


def readfile(name):
    data = (root / name).read_bytes()
    bf = name.endswith(".bf16")
    size = 2 if bf else 4
    assert len(data) == 65536 * size
    bits = struct.unpack("<65536" + ("H" if bf else "I"), data)
    if bf:
        data = struct.pack("<65536I", *(i << 16 for i in bits))
    values = struct.unpack("<65536f", data)
    assert all(math.isfinite(x) for x in values)
    return bits, values


def compare(ref, test):
    a, x = readfile(ref)
    b, y = readfile(test)
    diff = [i - j for i, j in zip(x, y)]
    aa, bb = [sum(x * x for x in z) for z in (x, y)]
    print(
        ref,
        test,
        "changed",
        sum(i != j for i, j in zip(a, b)),
        "of",
        len(a),
        "cosine",
        sum(i * j for i, j in zip(x, y)) / math.sqrt(aa * bb),
        "relative L2",
        math.sqrt(sum(d * d for d in diff) / aa),
        "max abs",
        max(map(abs, diff)),
    )


def rows(path):
    return [json.loads(x) for x in (root / path).read_text().splitlines()]


for n in (4128, 16512):
    med = {}
    for r in rows("moe.jsonl"):
        if r.get("tokens") != n or "times_ms" not in r:
            continue
        t = r["times_ms"]
        assert len(t) == 12
        med[r["mode"]] = statistics.median(t)
        assert math.isclose(med[r["mode"]], r["median_ms"])
        print(
            "MoE", n, r["mode"], min(t), med[r["mode"]], max(t), "ms (min/median/max)"
        )
    print("latency reduction", 100 * (1 - med["mx"] / med["bf16"]), "%")
    compare(f"mx-{n}-bf16.bf16", f"mx-{n}-mx.bf16")

by_rank = [rows(f"refstats{r}.jsonl") for r in range(4)]
med = {}
for mode in ("bf16", "int8", "mx"):
    timings = [
        next(r["forward_ms"] for r in records if r["mode"] == mode)
        for records in by_rank
    ]
    full = [max(values) for values in zip(*timings, strict=True)]
    med[mode] = statistics.median(full)
    print("Refiner", mode, min(full), med[mode], max(full), "ms (min/median/max)")
for mode in ("bf16", "int8"):
    print(mode, "to mx latency reduction", 100 * (1 - med["mx"] / med[mode]), "%")
    compare(f"avatar-{mode}.f32", "avatar-mx.f32")

records = rows("quant_order.jsonl")
assert records[-1] == {"done": "quant_order"}
for n in (4128, 16512):
    med = {}
    baseline = next(r["sha"] for r in rows("moe.jsonl")
                    if r.get("tokens") == n and r.get("mode") == "mx" and "sha" in r)
    for r in records:
        if r.get("tokens") != n:
            continue
        if "bit_differences" in r:
            assert r["bit_differences"] == 0 and r["total"] == n * 4096
        if "sha" in r:
            assert r["sha"] == baseline
        if "times_ms" in r:
            assert len(r["times_ms"]) == 12 and r["stable"]
            med[r["mode"]] = statistics.median(r["times_ms"])
            assert math.isclose(med[r["mode"]], r["median_ms"])
    print("FC1 order", n, med, "ms, latency reduction",
          100 * (1 - med["before_gather"] / med["baseline"]), "%")
