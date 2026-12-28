"""Test contract edges and replay each archived prediction against the live scorer."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
HERE = TASK / "authoring"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def materials():
    plan = json.loads((HERE / "protocol.json").read_bytes())
    for f, h in plan["files_sha256"].items():
        assert sha((TASK / f).read_bytes()) == h, f
    return plan


def receipt(trial, plan):
    start = datetime.fromisoformat(trial["start_utc"])
    end = datetime.fromisoformat(trial["end_utc"])
    assert datetime.fromisoformat(plan["frozen_utc"]) <= start < end
    assert (end - start).total_seconds() == trial["logged_session_seconds"]
    assert 0 < trial["elapsed_seconds"] <= trial["limit_seconds"]
    assert trial["termination"] == "Model sent a final message"
    assert trial["sandbox"]["mounts"] == [] and trial["sandbox"]["tools"] == [
        "shell",
        "view_image",
    ]
    assert trial["model"] == "gpt-6.3-astra" and trial["reasoning"] in {"high", "xhigh"}
    assert trial["report"]["valid"] and trial["report"]["passed"] == bool(
        trial["reward"]
    )
    control = "control_prefix" in trial
    assert (trial["images_shown"] == 0) == control
    prefix = plan["control_prefix"] if control else ""
    assert trial.get("control_prefix", "") == prefix
    assert trial["prompt_sha256"] == sha(
        prefix.encode() + (TASK / "instruction.md").read_bytes()
    )
    assert trial["assets"] == {
        p.removeprefix("environment/"): h
        for p, h in plan["files_sha256"].items()
        if p.startswith("environment/assets/") and (not control or p.endswith(".csv"))
    }
    assert trial["sandbox"]["network"] == "none" and trial["sandbox"]["web_search"] == 0
    raw = trial["prediction_utf8"].encode()
    assert len(raw) == trial["answer_bytes"] and sha(raw) == trial["answer_sha256"]
    return raw


def verify(tmp, plan):
    log = tmp / "log"
    work = tmp / "work"
    work.mkdir()
    path = work / "answer.json"
    env = dict(
        os.environ,
        VLE_WORKSPACE_DIR=str(work),
        VLE_LOG_DIR=str(log),
        VLE_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(raw, score, valid):
        path.unlink(missing_ok=True)
        if isinstance(raw, Path):
            path.symlink_to(raw)
        elif raw is not None:
            path.write_bytes(
                raw if isinstance(raw, bytes) else json.dumps(raw).encode()
            )
        for name in ("report.json", "reward.txt"):
            (log / name).unlink(missing_ok=True)
        subprocess.run(
            ["bash", TASK / "tests/test.sh"], env=env, check=True, timeout=15
        )
        reward = (log / "reward.txt").read_text().strip()
        report = json.loads((log / "report.json").read_bytes())
        assert (
            reward == str(score)
            and report["passed"] == bool(score)
            and report["valid"] == valid
        )
        return report

    import copy
    from itertools import chain

    truth = TASK / "tests/gt.json"
    good = truth.read_bytes()
    rows = json.loads(good)
    photos = [p for r in rows for p in r[6]]
    interior = [t for p in photos for t in p[1]]
    pieces = list(chain.from_iterable(r[:6] for r in rows))
    pieces.extend(k for l, b, r in photos for k in [l, r])
    pieces.extend(t[0] for t in interior)
    assert len(set(pieces)) == len(pieces) == 2760
    reordered = [r[:6] + [r[6][::-1]] for r in rows[::-1]]
    for obj in (good, rows[::-1], reordered, good.ljust(262144)):
        run(obj, 1, True)
    symlink = tmp / "other"
    symlink.write_bytes(good)
    bad = [
        None,
        symlink,
        b"",
        b"null",
        b"-Inf",
        b"NaN",
        b"Infinity",
        b"-Infinity",
        b"true",
        b"123",
        b"\xff",
        b"[] extra",
        b'{"a":1,"a":2}',
        b"[" * 1500 + b"]" * 1500,
        good + b"[]",
        good.ljust(262145),
        b"{}",
        [],
        rows[1:],
        rows + [rows[0]],
        rows[:-1] + rows[:1],
        [rows[0] + ["?"]] + rows[1:],
        [None] + rows[1:],
        [""] + rows[1:],
        [[rows[0][0]]] + rows[1:],
    ]
    no = 0
    for obj in bad:
        run(obj, 0, False)
        no += 1

    def change(route, new):
        nonlocal no
        a = copy.deepcopy(rows)
        b = a
        for j in route[:-1]:
            b = b[j]
        b[route[-1]] = new
        run(a, 0, False)
        no += 1

    for route in [[0, i] for i in range(6)] + [
        [0, 6, 0, 0],
        [0, 6, 0, 2],
        [0, 6, 0, 1, 0, 0],
    ]:
        value = rows
        for i in route:
            value = value[i]
        for invalid in [
            None,
            True,
            1,
            1.0,
            [],
            {},
            "",
            value.lower(),
            " " + value,
            value + " ",
            "P00",
            "T1921",
        ]:
            change(route, invalid)
    for route in [[0, 6], [0, 6, 0], [0, 6, 0, 1], [0, 6, 0, 1, 0]]:
        value = rows
        for j in route:
            value = value[j]
        for invalid in [[], None, "", False, {}, value[:-1], value + [None]]:
            change(route, invalid)
    for invalid in ["", None, "n", " R", "X", "90", True, 1, [], {}]:
        change([0, 6, 0, 1, 0, 1], invalid)
    for invalid in ["0", None, 0.0, 12.0, 1, True, False, 48, -48, -1, [], {}, 10**500]:
        change([0, 6, 0, 1, 0, 2], invalid)
    for text in [b"0e0", b"-12.0", b"NaN", b"true", b"1" * 8000]:
        marker = json.dumps(interior[0], separators=(",", ":")).encode()
        assert marker in good
        run(
            good.replace(marker, marker.rsplit(b",", 1)[0] + b"," + text + b"]", 1),
            0,
            False,
        )
        no += 1
    for route, value in [
        ([0, 6, 0, 0], photos[1][0]),
        ([0, 6, 0, 2], photos[1][2]),
        ([0, 6, 0, 1, 0, 0], interior[1][0]),
        ([0, 2], rows[1][2]),
    ]:
        change(route, value)
    print(
        "Accepted four equivalent correct answers. Rejected",
        no,
        "malformed or unavailable submissions.",
    )
    spec = importlib.util.spec_from_file_location("scorer", TASK / "tests/evaluate.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    count = 0
    a = copy.deepcopy(rows)

    def wrong(full=58, once=False, **expect):
        nonlocal count
        m = scorer.check(a, rows)
        assert m["valid"] and not m["passed"] and m["correct_entries"] == full, m
        assert all(m[k] == v for k, v in expect.items()), m
        if once:
            assert m == run(a, 0, True)
        count += 1

    for j in range(6):
        for i in range(len(rows)):
            v = (i + 1) % len(rows)
            a[i][j], a[v][j] = a[v][j], a[i][j]
            wrong(once=i == 0, correct_drawing_sets=58)
            if j == 0:
                a = copy.deepcopy(rows)
            else:
                a[i][j], a[v][j] = a[v][j], a[i][j]
    for i in range(len(rows)):
        v = (i + 1) % len(rows)
        for j in range(4):
            a[i][6][j], a[v][6][j] = a[v][6][j], a[i][6][j]
            wrong(
                once=i == 0 and j == 0,
                correct_photographs=240,
                correct_photo_owners=238,
            )
            for d in (0, 2):
                a[i] = copy.deepcopy(rows[i])
                a[v] = copy.deepcopy(rows[v])
                first, second = a[i][6][j], a[v][6][j]
                first[d], second[d] = second[d], first[d]
                wrong(
                    once=i == 0 and j == 0,
                    correct_right_margins=238,
                    correct_photographs=238,
                )
            a[i] = copy.deepcopy(rows[i])
            a[v] = copy.deepcopy(rows[v])
    for i, r in enumerate(a):
        for j, (_, body, _) in enumerate(r[6]):
            for k, t in enumerate(body):
                first = i == j == k == 0
                original = t[1]
                t[1] = "H" if original == "N" else "N"
                wrong(
                    59,
                    first,
                    correct_flip_codes=1919,
                    correct_shifts=1920,
                    correct_strips=1919,
                    correct_photographs=239,
                )
                t[1] = original
                original = t[2]
                t[2] = 12 if original == 0 else 0
                wrong(
                    59,
                    first,
                    correct_flip_codes=1920,
                    correct_shifts=1919,
                    correct_strips=1919,
                    correct_photographs=239,
                )
                t[2] = original
                l = (k + 1) % 8
                body[k], body[l] = body[l], body[k]
                wrong(
                    59,
                    first,
                    correct_strip_locations=1918,
                    correct_strips=1918,
                    correct_photographs=239,
                )
                body[k], body[l] = body[l], body[k]
    assert a == rows
    print("Rejected", count, "valid but incorrect submissions.")
    excluded = json.loads((HERE / "interrupted.json").read_bytes())["attempts"]
    for event in excluded:
        assert event["excluded"] and event["completion"] in {
            "limit",
            "error",
            "invalid",
            "late",
        }
        assert not (HERE / f"blind_{event['attempt']}.json").exists()
        obj = event["partial_artifact"]
        if obj and obj["valid"]:
            data = obj["utf8"].encode()
            assert sha(data) == obj["sha256"]
            actual = run(data, int(obj["complete_entries"] == len(rows)), True)
            assert obj["complete_entries"] == actual["correct_entries"]
            assert obj["correct_photo_owners"] == actual["correct_photo_owners"]
    for fp in sorted(HERE.glob("blind_q-*.json")) + [HERE / "text_control.json"]:
        trial = json.loads(fp.read_bytes())
        actual = run(receipt(trial, plan), trial["reward"], True)
        assert trial["report"] == actual
        print(
            trial["trial"],
            actual["correct_entries"],
            "entries",
            actual["correct_photographs"],
            "photos",
            trial["reward"],
            "reward",
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        verify(Path(root), materials())
