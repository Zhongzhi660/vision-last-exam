"""Replay the component study with no author-supplied recognition notes."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from reading_inputs import (
    CHECK,
    HERE,
    PROMPT,
    PROTOCOL,
    TASK,
    comparison_requests,
    export,
    plans,
)
from scipy.optimize import linear_sum_assignment


def parse(message):
    text = message.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    try:
        return json.loads(text)
    except ValueError:
        return None


def score(rows, restored, answers):
    keys = sorted(restored)
    scores = np.zeros((2, len(keys), len(rows)), dtype=np.int64)
    skipped = []
    for case, record in zip(plans(rows, restored), answers, strict=True):
        res = parse(record["text"])
        if type(res) is not list or len(res) != 5:
            skipped.extend(case["cards"])
            continue
        for k, entry in zip(case["cards"], res):
            try:
                rank = entry["rank"]
                if not (
                    isinstance(rank, list)
                    and len(rank) == 4
                    and len(set(rank)) == 4
                    and all(type(i) is int and 1 <= i <= len(rows) for i in rank)
                ):
                    raise ValueError("Invalid ranking")
                confidence = {"high": 12, "medium": 9, "low": 6}[
                    entry["confidence"].lower()
                ]
            except (ValueError, TypeError, KeyError, AttributeError):
                skipped.append(k)
                continue
            cols = [case["order"][i - 1] for i in rank]
            scores[case["pass_id"], keys.index(k), cols] = [confidence, 4, 2, 1]
    return scores, skipped


def match(s):
    return linear_sum_assignment(-np.repeat(s, 4, axis=1))[1] // 4


def groups(s, assigned, maximum=6):
    # Use disagreements between either pass and the pooled assignment.
    # Accumulate the weaker of the two scores across photos as edge strength.
    pooled = s.sum(0)
    edges = set()
    for i, g in enumerate(assigned):
        for row in s[:, i]:
            if row.max() and row.argmax() != g:
                edges.add(tuple(sorted((int(g), int(row.argmax())))))

    def strength(edge):
        a, b = edge
        return -int(np.minimum(pooled[:, a], pooled[:, b]).sum()), a, b

    label = np.arange(s.shape[-1])
    for a, b in sorted(edges, key=strength):
        i, j = label[a], label[b]
        if i != j and np.sum((label == i) | (label == j)) <= maximum:
            label[label == max(i, j)] = min(i, j)
    for i in sorted(set(label)):
        ids = np.flatnonzero(label == i)
        if len(ids) > 1:
            yield ids.tolist()


def comparisons(rows, restored, s):
    keys = sorted(restored)
    assigned = match(s.sum(0))
    rng = random.Random(2951183)
    tasks = []
    for group in groups(s, assigned):
        choices = [rows[j][0] for j in group]
        pics = [k for k, g in zip(keys, assigned) if g in group]
        rng.shuffle(choices)
        rng.shuffle(pics)
        tasks.append({"designs": choices, "cards": pics})
    rng.shuffle(tasks)
    return tasks


def restrict(guess, cases, records):
    answer = guess.copy()
    skipped = []
    for j, (case, record) in enumerate(zip(cases, records, strict=True), 1):
        parsed = parse(record["text"])
        labels = case["designs"]
        expected = Counter({chr(i + 65): 4 for i in range(len(labels))})
        values = parsed.get("assign") if type(parsed) is dict else None
        if type(values) is not str or Counter(values) != expected:
            skipped.append(j)
            continue
        for k, char in zip(case["cards"], values, strict=True):
            answer[k] = labels[ord(char) - 65]
    return answer, skipped


def allocations(rows, restored, s, cases, checks):
    keys = sorted(restored)

    def encode(r):
        return {k: rows[i][0] for k, i in zip(keys, r)}

    result = {}
    for n, model in enumerate(s, 1):
        result[f"first_{n}"] = {
            k: rows[i][0] if q.max() else None
            for k, i, q in zip(keys, model.argmax(1), model)
        }
        result[f"allocated_{n}"] = encode(match(model))
    result["pooled"] = encode(match(s.sum(0)))
    result["checked"], skipped = restrict(result["pooled"], cases, checks)
    return result, skipped


def report(result, rows, restored):
    # This is the only scoring phase. No predicted links are adjusted here.
    truth = json.loads((TASK / "tests/gt.json").read_bytes())
    assert [r[:6] for r in truth] == rows
    assert restored == {p[0]: p for r in truth for p in r[6]}
    ref = {p[0]: r[0] for r in truth for p in r[6]}
    for name, owner in result.items():
        right = sum(owner[k] == p for k, p in ref.items())
        complete = sum(
            {k for k in ref if owner[k] == r[0]} == {p[0] for p in r[6]} for r in truth
        )
        wrong = [k for k in sorted(ref) if owner[k] != ref[k]]
        print(
            name,
            right,
            "of",
            len(ref),
            "photos,",
            complete,
            "of",
            len(rows),
            "exact groups. Mismatches",
            *wrong,
        )


def check_hashes(entries, digests):
    assert [r["input_sha256"] for r in entries] == list(digests.values())


def replay(record, rows, restored, images=False):
    assert record["protocol"] == PROTOCOL
    assert record["prompt"] == PROMPT and record["pair_prompt"] == CHECK
    root = TASK / "environment/assets"
    s, skipped = score(rows, restored, record["catalogue"])
    cases = comparisons(rows, restored, s)
    assert cases == record["cases"]
    if images:
        check_hashes(record["catalogue"], export(rows, restored, root))
        check_hashes(
            record["comparisons"], comparison_requests(rows, restored, root, cases)
        )
        print("All image and request digests reproduced")
    result, invalid = allocations(rows, restored, s, cases, record["comparisons"])
    print("Skipped rankings", skipped, "invalid comparisons", invalid)
    assert result == record["predictions"]
    report(result, rows, restored)


if __name__ == "__main__":
    if len(sys.argv) > 2 and not sys.argv[1].startswith("--"):
        rows = json.loads(Path(sys.argv[1]).read_bytes())["rows"]
        restored = json.loads(Path(sys.argv[2]).read_bytes())
    else:
        from drawings import reconstruct
        from restore import recover

        rows = reconstruct(TASK / "environment/assets")
        restored = recover(TASK / "environment/assets")
    replay(
        json.loads((HERE / "catalogue.json").read_bytes()),
        rows,
        restored,
        "--images" in sys.argv,
    )
