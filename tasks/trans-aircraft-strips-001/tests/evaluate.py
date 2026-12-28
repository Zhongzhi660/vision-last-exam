"""Exact aircraft group, margin, orientation, order and registration checks."""

import json
import sys
from pathlib import Path

LIMIT = 262144
DRAWINGS = "PFSUVW"


def reject(_):
    raise ValueError("Invalid value")


def invalid(reason):
    return {"valid": False, "passed": False, "reason": reason}


def seq(obj, size):
    return type(obj) is list and len(obj) == size


def string(obj):
    return type(obj) is str


def check(guess, truth):
    if not seq(guess, 60):
        return invalid("need 60 entries")
    inventory = {k: [] for k in DRAWINGS + "LRT"}
    for entry in guess:
        if not seq(entry, 7) or not all(map(string, entry[:6])) or not seq(entry[6], 4):
            return invalid("entry shape")
        for k, v in zip(DRAWINGS, entry[:6]):
            inventory[k].append(v)
        for photo in entry[6]:
            if (
                not seq(photo, 3)
                or not string(photo[0])
                or not string(photo[2])
                or not seq(photo[1], 8)
            ):
                return invalid("photograph shape")
            inventory["L"].append(photo[0])
            inventory["R"].append(photo[2])
            for strip in photo[1]:
                if not seq(strip, 3) or not string(strip[0]):
                    return invalid("strip shape")
                _, op, dy = strip
                if not string(op) or op not in ("N", "H", "V", "R"):
                    return invalid("strip operation")
                if type(dy) is not int or dy not in (-24, -12, 0, 12, 24):
                    return invalid("strip displacement")
                inventory["T"].append(strip[0])
        entry[6].sort(key=lambda a: a[0])
    for key, ids in inventory.items():
        count, width = (
            (60, 2) if key in DRAWINGS else ((1920, 4) if key == "T" else (240, 3))
        )
        if len(ids) != count or set(ids) != {
            f"{key}{i:0{width}}" for i in range(1, count + 1)
        }:
            return invalid(f"missing, repeated or unknown ID in {key}")
    guess.sort(key=lambda x: x[0])

    def index(rows):
        shots = {}
        slices = {}
        for entry in rows:
            for left, body, right in entry[6]:
                shots[left] = (entry[0], body, right)
                for pos, (k, op, dy) in enumerate(body):
                    slices[k] = (left, pos, op, dy)
        return shots, slices

    shots, parts = index(guess)
    ref, expected = index(truth)
    # These diagnostics do not award partial credit. Inspect photos by left ID.
    return {
        "valid": True,
        "passed": guess == truth,
        "correct_entries": sum(x == y for x, y in zip(guess, truth)),
        "correct_drawing_sets": sum(x[:6] == y[:6] for x, y in zip(guess, truth)),
        "correct_drawing_links": sum(
            x[i] == y[i] for x, y in zip(guess, truth) for i in range(1, 6)
        ),
        "correct_photo_owners": sum(shots[k][0] == v[0] for k, v in ref.items()),
        "correct_right_margins": sum(shots[k][2] == v[2] for k, v in ref.items()),
        "correct_photographs": sum(shots[k][1:] == v[1:] for k, v in ref.items()),
        "correct_strip_locations": sum(
            parts[k][:2] == v[:2] for k, v in expected.items()
        ),
        "correct_flip_codes": sum(parts[k][2] == v[2] for k, v in expected.items()),
        "correct_shifts": sum(parts[k][3] == v[3] for k, v in expected.items()),
        "correct_strips": sum(parts[k] == v for k, v in expected.items()),
        "wrong_entries": [y[0] for x, y in zip(guess, truth) if x != y],
    }


def evaluate(path):
    truth = json.loads(Path(__file__).with_name("gt.json").read_bytes())
    try:
        if path.is_symlink() or not path.is_file():
            return invalid("missing file")
        with path.open("rb") as stream:
            data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            return invalid("answer too large")
        answer = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject,
            parse_float=reject,
            parse_constant=reject,
        )
        return check(answer, truth)
    except (OSError, ValueError, ArithmeticError, RecursionError):
        return invalid("malformed or unreadable answer")


if __name__ == "__main__":
    submit, reward, report = map(Path, sys.argv[1:])
    result = evaluate(submit)
    report.write_text(json.dumps(result, indent=2) + "\n")
    reward.write_text(str(int(result["passed"])) + "\n")
