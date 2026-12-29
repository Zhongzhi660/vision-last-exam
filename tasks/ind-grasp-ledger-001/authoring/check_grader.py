"""Probe the actual verifier, including decimal and Euclidean tolerance edges."""

from copy import deepcopy
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TESTS = Path(__file__).resolve().parents[1] / "tests"
GOLD = json.loads((TESTS / "gt.json").read_text())


def mutate(field, value):
    altered = deepcopy(GOLD)
    altered["A"][0][field] = value
    return json.dumps(altered)


def edge(field, delta):
    base = GOLD["A"][0][field]
    with localcontext() as ctx:
        ctx.prec = 110
        if type(delta) is tuple:
            v = [str(Decimal(str(a)) + b) for a, b in zip(base, delta, strict=True)]
            return mutate(field, "VALUE").replace('"VALUE"', "[" + ",".join(v) + "]")
        return mutate(field, "VALUE").replace(
            '"VALUE"', str(Decimal(str(base)) + delta)
        )


def cases():
    yield "truth", json.dumps(GOLD), 1
    yield "permuted keys", json.dumps(GOLD, sort_keys=True), 1
    for k in ["A", "B", "C"]:
        for i in range(len(GOLD[k])):
            obj = deepcopy(GOLD)
            del obj[k][i]
            yield f"{k} missing {i}", json.dumps(obj), 0
        obj = deepcopy(GOLD)
        obj[k].append(obj[k][0])
        yield k + " additional row", json.dumps(obj), 0
        obj = deepcopy(GOLD)
        obj[k].reverse()
        yield k + " wrong order", json.dumps(obj), 0
    eps = Decimal("1e-70")
    for k, bound in [
        ("open_s", "0.22"),
        ("close_s", "0.22"),
        ("gap_mm", "5"),
        ("peak_z_mm", "25"),
    ]:
        for sign in [1, -1]:
            val = sign * Decimal(bound)
            yield f"{k} at edge {sign}", edge(k, val), 1
            yield f"{k} outside edge {sign}", edge(k, val + sign * eps), 0
        for v in [None, True, False, str(GOLD["A"][0][k]), [], {}]:
            yield f"{k} nonnumeric {v}", mutate(k, v), 0
    for k in ["at_close_mm", "at_open_mm"]:
        for sign in [1, -1]:
            yield f"{k} axis {sign}", edge(k, (0, 0, 55 * sign)), 1
            yield f"{k} Euclidean exact {sign}", edge(k, (33 * sign, 44, 0)), 1
            yield f"{k} Euclidean outside {sign}", edge(k, (33 * sign, 44, eps)), 0
        for v in [[], [1, 2], GOLD["A"][0][k] + [0], None, {}]:
            yield k + " vector shape", mutate(k, v), 0
        for i in range(3):
            v = GOLD["A"][0][k].copy()
            v[i] = str(v[i])
            yield f"{k} string component {i}", mutate(k, v), 0
    s = json.dumps(GOLD)
    for k in GOLD["A"][0]:
        obj = deepcopy(GOLD)
        del obj["A"][0][k]
        yield k + " missing", json.dumps(obj), 0
        yield k + " duplicate", s.replace(f'"{k}":', f'"{k}":0,"{k}":', 1), 0
    for token in [
        "NaN",
        "-Infinity",
        "Infinity",
        "1e9999",
        "1e-201",
        "9" * 120,
        "true",
    ]:
        yield (
            "bad literal " + token[:12],
            mutate("gap_mm", "VALUE").replace('"VALUE"', token),
            0,
        )
    yield "equal repeated key", s.replace('"A":', '"A":[],"A":', 1), 0
    yield "space inside key", s.replace('"B":', '" B":', 1), 0
    yield "extra key", s.replace('"A":', '"D":[],"A":', 1), 0
    yield "BOM", "\ufeff" + s, 0
    yield "invalid UTF-8", b"\xff\x00", 0
    yield "trailing data", s + " false", 0
    yield "size exactly", s.ljust(1048576), 1
    yield "oversize", s.ljust(1048577), 0
    yield "missing", None, 0
    yield "directory", "DIR", 0
    yield "symlink", "LINK", 0


def check():
    n = 0
    with TemporaryDirectory() as d, localcontext() as ctx:
        ctx.prec = 110
        root = Path(d)
        output = root / "answer.json"
        logs = root / "logs"
        env = dict(
            os.environ,
            VLE_WORKSPACE_DIR=d,
            VLE_LOG_DIR=str(logs),
            VLE_PYTHON=sys.executable,
        )
        for name, payload, want in cases():
            if payload == "DIR":
                output.mkdir()
            elif payload == "LINK":
                output.symlink_to(TESTS / "gt.json")
            elif payload is not None:
                output.write_bytes(
                    payload if type(payload) is bytes else payload.encode("utf-8")
                )
            for f in [logs / "reward.txt", logs / "report.json"]:
                f.unlink(missing_ok=True)
            subprocess.run(
                ["bash", str(TESTS / "test.sh")], env=env, check=True, timeout=15
            )
            assert (logs / "reward.txt").read_text().strip() == str(want), name
            assert json.loads((logs / "report.json").read_text())["reward"] == want, (
                name
            )
            assert not (logs / "reward.json").exists()
            if output.is_dir():
                output.rmdir()
            else:
                output.unlink(missing_ok=True)
            n += 1
    print(n, "shell verifier cases passed")


if __name__ == "__main__":
    check()
