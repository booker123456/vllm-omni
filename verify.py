"""Verify paired activation slices, raw records and medians with Python 3.10+."""

import csv
import json
import math
import statistics as st
import struct
from pathlib import Path

root = Path(__file__).parent


def records(name):
    data = [json.loads(line) for line in (root / name).read_text().splitlines()]
    assert data[-1]["done"]
    return data


def values(file):
    data = file.read_bytes()
    if file.suffix == ".bf16":
        assert len(data) == 512
        data = b"".join(b"\0\0" + data[i : i + 2] for i in range(0, len(data), 2))
    nums = struct.unpack("<256f", data)
    assert all(map(math.isfinite, nums))
    return nums


def check_samples():
    files = sorted((root / "samples").glob("*-nd-*"))
    assert len(files) == 26, len(files)
    for file in files:
        a, b = values(file), values(file.with_name(file.name.replace("-nd-", "-nz-")))
        l2 = (sum((x - y) ** 2 for x, y in zip(a, b)) / sum(x * x for x in a)) ** 0.5
        print(
            file.name, "sample differences", sum(x != y for x, y in zip(a, b)), "sample rel L2", f"{l2:.6g}"
        )
        if "control" in file.name or "native" in file.name:
            assert a == b


def add(scope, case, tokens, nd, nz, metric, l2, repeat_nd="", repeat_nz=""):
    def fmt(x):
        return f"{x:.7g}"

    assert len(nd) == len(nz) == 12 and min(nd + nz) > 0
    a, b = map(st.median, (nd, nz))
    print(scope, case, tokens, fmt(a), fmt(b), fmt(100 * (1 - b / a)), fmt(l2))
    rows.append(
        [
            scope,
            case,
            tokens,
            fmt(a),
            fmt(b),
            fmt(100 * (1 - b / a)),
            metric,
            fmt(l2),
            repeat_nd,
            repeat_nz,
            *nd,
            *nz,
        ]
    )


rows = []
for run in ["first", "layer"]:
    for r in records(run + ".jsonl"):
        if "ops" in r:
            assert all((f == 29) == (r["fmt"] == "nz") for _, _, f in r["ops"])
        if "name" in r:
            a, b = [r["samples"][f] for f in ["nd", "nz"]]
            assert (st.median(a), st.median(b)) == (r["nd"], r["nz"])
            add(run, r["name"], r["n"], a, b, "full output", r["relative_l2"])
assert len(rows) == 20
checks = 0
fixed = 0
nd = {}
for r in records("backbone.jsonl"):
    if "nz_count" in r:
        assert r["nz_count"] == (345 if r["fmt"] == "nz" else 0)
    if "stable_mismatch" in r and r["fmt"] == "nz":
        fixed += 1
        assert r["stable_mismatch"] == 0
    if "operator_control" in r:
        checks += 1
        op = r["operator_control"]
        assert op["linear"]["calls"] == 289 * 4 and op["gmm"]["calls"] == 28 * 4
        assert op["linear"]["mismatch"] == op["gmm"]["mismatch"] == 0
        assert op["nd_nz"]["calls"] == 28 * 4 and op["nd_nz"]["max_l2"] < 1e-6
    if "times" in r:
        assert r["median"] == st.median(r["times"])
        key = r["mode"] + "_" + r["backend"], r["tokens"]
        if r["fmt"] == "nd":
            nd[key] = r
        else:
            a = nd[key]
            add(
                "backbone",
                *key,
                a["times"],
                r["times"],
                "median over 144 ND/NZ pairs",
                r["cross_l2"][1],
                a["repeat_l2"][1],
                r["repeat_l2"][1],
            )
            if r["backend"] == "native":
                assert max(r["cross_l2"]) == 0
assert fixed == checks == 4 and len(rows) == 26
check_samples()
with (root / "results.csv").open("w", newline="") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "scope",
            "case",
            "tokens",
            "nd_ms",
            "nz_ms",
            "reduction_percent",
            "l2_scope",
            "relative_l2",
            "nd_repeat_median_l2",
            "nz_repeat_median_l2",
            *[f"{f}_ms_{i + 1}" for f in ["nd", "nz"] for i in range(12)],
        ]
    )
    w.writerows(rows)
