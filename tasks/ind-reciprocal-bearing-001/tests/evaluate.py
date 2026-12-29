"""Binary scoring for six body-fixed pointing traces."""

import json
import math
import os
from pathlib import Path
import stat
import sys

MAX_BYTES = 65536
EPS = 1e-10


def invalid_number(value):
    raise ValueError("Only JSON integers are accepted")


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def read_answer(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError("Invalid input file")
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Oversize input")
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=invalid_number, parse_constant=invalid_number)


def unit(v):
    norm = math.hypot(*v)
    if norm == 0:
        raise ValueError("Zero vector")
    return tuple(x / norm for x in v)


def submitted(row):
    if type(row) is not list or len(row) != 180:
        raise ValueError("Invalid trace")
    result = []
    for v in row:
        if type(v) is not list or len(v) != 3:
            raise ValueError("Expected a triple")
        if any(type(k) is not int or abs(k) > 10000 for k in v):
            raise ValueError("Invalid component")
        result.append(unit(v))
    return result


def rms(values):
    return math.sqrt(math.fsum(x * x for x in values) / len(values))


def metrics(row, reference):
    submitted_vectors = submitted(row)
    # An angle on the unit sphere equals twice the arcsine of half a chord.
    errors = [tuple(x - y for x, y in zip(a, unit(d), strict=True))
              for a, d in zip(submitted_vectors, reference, strict=True)]
    theta = [math.degrees(2 * math.asin(min(1, math.hypot(*e) / 2))) for e in errors]
    increments = [math.dist(a, b) for a, b in zip(errors, errors[1:])]
    return (rms(theta), max(rms(theta[i:i+10]) for i in range(171)), rms(increments))


def grade(answer, reference):
    if type(answer) is not dict or answer.keys() != reference.keys():
        return False
    for pair, expected in reference.items():
        overall, window, change = metrics(answer[pair], expected)
        if overall > 7 + EPS or window > 15 + EPS or change > 0.12 + EPS:
            return False
    return True


def main():
    answer_path, reward_path, report_path = map(Path, sys.argv[1:4])
    reference = json.loads(Path(__file__).with_name("gt.json").read_bytes())
    try:
        reward = int(grade(read_answer(answer_path), reference))
    except (OSError, ValueError, OverflowError, RecursionError):
        reward = 0
    reward_path.write_text(f"{reward}\n", encoding="ascii")
    report_path.write_text(json.dumps({"reward": reward}) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
