"""Small strict JSON reader and fail-closed binary reward writer."""

import json
import sys
from decimal import Decimal
from pathlib import Path

LIMIT = 1048576


def stop(_):
    raise ValueError("unsupported JSON literal")


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key != key.strip() or key in obj:
            raise ValueError("noncanonical or repeated key")
        obj[key] = value
    return obj


def load(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing regular file")
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("size")
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=unique,
        parse_constant=stop,
        parse_float=Decimal,
    )


def run(grade):
    path, reward_path, report_path = map(Path, sys.argv[1:4])
    reward = 0
    status = "invalid submission"
    try:
        submitted = load(path)
        truth = load(Path(__file__).with_name("gt.json"))
        ok = grade(submitted, truth)
        reward = 1 if ok is True else 0
        status = "pass" if reward else "failed the stated rule"
    except Exception:
        pass
    reward_path.write_text(str(reward) + "\n", encoding="ascii")
    report_path.write_text(
        json.dumps({"reward": reward, "status": status}) + "\n", encoding="utf-8"
    )
