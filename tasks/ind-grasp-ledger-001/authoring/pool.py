"""Optional post hoc source-pool audit, independent of the audiovisual solution."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
import h5py
import numpy as np
import fetch
from crosscheck import operations

HERE = Path(__file__).resolve().parent


def check(records, cache, offline):
    with (HERE / "pool.csv").open() as f:
        members = list(csv.DictReader(f))
    dest = fetch.PLAN["inputs"]
    roles = {n: "calibration" for n in fetch.PLAN["calibration"]}
    roles.update({v: k for k, v in fetch.PLAN["tests"].items()})
    size_order = {r["record"]: r["sha256"] for r in members}
    if not all(size_order[k] == v for k, v in dest.items()):
        raise ValueError("hash")
    cache.mkdir(parents=True, exist_ok=True)
    tail = fetch.part(fetch.SIZE - fetch.TAIL, fetch.TAIL, cache, offline)
    with ZipFile(fetch.Directory(tail)) as z:
        order = sorted(
            (q for q in z.infolist() if q.filename.endswith(".h5")),
            key=lambda q: q.compress_size,
        )[:14]
    assert [Path(q.filename).stem for q in order] == list(size_order)
    fetch.PLAN["inputs"] = size_order
    fetch.fetch(records, cache, offline)
    out = []
    for name in size_order:
        with h5py.File(records / (name + ".h5")) as h:
            t = h["timestamps/gripper_positions"][:] - h["timestamps/measured_force"][0]
            w = h["robot_state/gripper_positions"][:].sum(axis=1) * 1000
        n = len(list(operations(t, w)))
        assert (n >= 6) == (name in dest)
        out.append((name, n, roles.get(name, "unused")))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    check(a.source, a.cache or a.source / ".ranges", a.offline)
