"""Exercise the binary verifier through its file interface, including each boundary."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

TESTS = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(TESTS))
import evaluate


def normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def encode(vectors):
    return np.rint(vectors*10000).astype(int).tolist()


def stats(actual, expected):
    a, b = normalize(np.array(actual)), normalize(np.asarray(expected))
    dot = np.clip(np.sum(a*b, axis=1), -1, 1)
    degrees = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), dot))
    windows = np.convolve(degrees**2, np.ones(10)/10, "valid")
    return np.sqrt([
        np.mean(degrees**2), windows.max(),
        np.mean(np.sum(np.diff(a-b, axis=0)**2, axis=1)),
    ])


def perturb(directions, angles):
    # Construct a continuous tangent field to isolate angular and change tests.
    tangent = np.zeros_like(directions)
    v = np.eye(3)[np.argmin(abs(directions[0]))]
    for i, d in enumerate(directions):
        v = normalize(v-(d@v)*d)
        tangent[i] = v
    radians = np.deg2rad(angles[:, None])
    return np.cos(radians)*directions + np.sin(radians)*tangent


def cases(reference):
    clean = {k: encode(np.array(row)) for k, row in reference.items()}
    line = json.dumps(clean).encode()
    yield "rounded_truth", line, 1
    yield "reordered", json.dumps(dict(reversed(list(clean.items())))).encode(), 1
    yield "exact_size_limit", line.ljust(65536), 1
    yield "too_large", line.ljust(65537), 0
    yield "missing", None, 0
    yield "directory", "directory", 0
    yield "fifo", "fifo", 0
    yield "symlink_to_valid", "symlink", 0
    for key, payload in {
        "empty": b"", "garbage": b"abc", "bom": b"\xef\xbb\xbf"+line,
        "not_utf8": b"\xff"+line, "second_document": line+line,
        "array": b"[]", "null": b"null", "deep": b"["*6000+b"]"*6000,
        "duplicate_key": b'{"BC":null,'+line[1:],
        "escaped_duplicate": b'{"B\\u0043":null,'+line[1:],
        "unknown_key": b'{"extra":0,'+line[1:],
        "spaced_key": b'{" BC":0,'+line[1:],
        "missing_key": json.dumps({k: x for k, x in clean.items() if k != "TB"}).encode(),
    }.items():
        yield key, payload, 0
    for label, bad in {
        "short_trace": clean["BC"][:-1], "long_trace": clean["BC"]+[clean["BC"][-1]],
        "scalar_trace": 0, "nested_trace": [clean["BC"]],
    }.items():
        yield label, json.dumps({**clean, "BC": bad}).encode(), 0
    for label, item in {
        "bool": True, "float": 1.0, "nan": float("nan"), "infinity": float("inf"),
        "too_high": 10001, "too_low": -10001, "string": "1", "array_component": [1],
    }.items():
        bad = copy.deepcopy(clean)
        bad["TC"][-1][-1] = item
        yield label, json.dumps(bad).encode(), 0
    for label, vector in {
        "zero": [0, 0, 0], "short": [1, 2], "long": [1, 2, 3, 4],
        "dict": {"x": 1, "y": 2, "z": 3}, "null_vector": None,
    }.items():
        bad = copy.deepcopy(clean)
        bad["BT"][0] = vector
        yield label, json.dumps(bad).encode(), 0
    for pair in reference:
        bad = copy.deepcopy(clean)
        bad[pair][-1] = [-v for v in bad[pair][-1]]
        yield f"one_antipodal_update_{pair}", json.dumps(bad).encode(), 0

    target = normalize(np.array(reference["CT"]))
    limits = np.array([7., 15., 0.12])
    for axis, start in [(0, 0), (1, 0), (1, 85), (1, 170), (2, 0)]:
        for sign in (-1, 1):
            level = limits[axis] + sign*(0.01 if axis < 2 else 0.0002)
            if axis == 0:
                angles = np.full(len(target), level)
            elif axis == 1:
                angles = np.zeros(len(target))
                angles[start:start+10] = level
            else:
                low, high = 1., 6.
                for _ in range(24):
                    angle = (low+high)/2
                    angles = angle*(-1.)**np.arange(len(target))
                    if stats(perturb(target, angles), target)[2] < level:
                        low = angle
                    else:
                        high = angle
            row = encode(perturb(target, angles))
            measured = stats(row, target)
            np.testing.assert_allclose(measured, evaluate.metrics(row, target), atol=1e-11, rtol=0)
            expected = np.ones(3, bool)
            expected[axis] = sign < 0
            np.testing.assert_array_equal(measured <= limits, expected)
            key = f"metric_{axis}_at_{start}_aim_{level:.4f}"
            yield key, json.dumps({**clean, "CT": row}).encode(), int(sign < 0)


def check(root):
    gt = json.loads((TESTS / "gt.json").read_bytes())
    case_log = {}
    answer = root / "answer.json"
    logs = root / "report"
    good = root / "valid.json"
    env = dict(os.environ, VLE_PYTHON=sys.executable, VLE_LOG_DIR=str(logs),
               VLE_WORKSPACE_DIR=str(root))
    for key, data, expected in cases(gt):
        if key == "rounded_truth":
            good.write_bytes(data)
        if data == "directory":
            answer.mkdir()
        elif data == "fifo":
            os.mkfifo(answer)
        elif data == "symlink":
            answer.symlink_to(good)
        elif data is not None:
            answer.write_bytes(data)
        for path in [logs / "reward.txt", logs / "report.json"]:
            path.unlink(missing_ok=True)
        run = subprocess.run(["bash", str(TESTS / "test.sh")], env=env, timeout=10,
                             cwd=root, check=True, capture_output=True)
        assert not run.stdout and not run.stderr
        actual = (logs / "reward.txt").read_bytes()
        assert actual == f"{expected}\n".encode(), (key, actual)
        assert json.loads((logs / "report.json").read_bytes()) == {"reward": expected}
        if answer.is_dir():
            answer.rmdir()
        else:
            answer.unlink(missing_ok=True)
        case_log[key] = expected
    # Directly isolate the numerical guard when an integer input cannot hit
    # a particular floating-point boundary exactly.
    for i in range(3):
        for multiplier in (0, 1, 1.01):
            metrics = [7., 15., 0.12]
            metrics[i] += multiplier*1e-10
            with patch.object(evaluate, "metrics", return_value=metrics):
                assert evaluate.grade(gt, gt) == (multiplier <= 1)
    return {"file_case_count": len(case_log), "numeric_guard_cases": 9, "rewards": case_log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    with tempfile.TemporaryDirectory(dir=parser.parse_args().scratch) as tmp:
        print(json.dumps(check(Path(tmp).resolve()), indent=2))
