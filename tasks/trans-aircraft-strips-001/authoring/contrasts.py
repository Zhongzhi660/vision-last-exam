"""Check the nearest competitors and the individual visual requirements that matter."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from catalogue import check_hashes, parse
from photo_audit import audit
from reading_inputs import HERE, TASK, comparison_requests

PROMPT = """Compare these lettered aircraft designs to the numbered photographs. Each design has two triplets showing plan, head-on and side views. Use visible structural evidence, allowing for differences of viewpoint, markings, equipment and variants. In particular, some designs can use either wheels or floats. Match every numbered photograph to a design, using each letter the indicated number of times. Return only a JSON object with "assign" as one string of capital letters in picture order, and "cue" as one short visual justification per picture in a list of strings."""
PLAN = """Use all components with more than one feasible cover. Take the photographs that change between the best and next distinct cover in each component. Also omit each individual required picture trait in turn and take the photographs that change in the first newly tied or preferred cover, when one exists. Keep all such cases. Randomize design order, photo order and case order. Use only the candidate drawings and affected pictures, with capacities common to both alternatives. No proposed choices, page keys, class names or feedback. Score the first completed response to each case. This is a restricted check of visually close alternatives selected with the worked solution, not a blind whole-task trial."""


def prompt(case):
    counts = ", ".join(f"{chr(65 + i)} = {n}" for i, n in enumerate(case["counts"]))
    return PROMPT + " Required numbers of pictures by design are " + counts + "."


def contrasts(proof):
    rng = random.Random(928343)
    cases = []

    def include(test, changes):
        cards = sorted(changes)
        a, b = [Counter(changes[k][i] for k in cards) for i in (0, 1)]
        assert a == b
        planes = sorted(a)
        rng.shuffle(planes)
        rng.shuffle(cards)
        cases.append(
            {
                "test": test,
                "designs": planes,
                "cards": cards,
                "counts": [a[p] for p in planes],
            }
        )

    for k, t in sorted(proof["blocks"].items()):
        include("runner-up " + k, t["moves"])
    for k, t in sorted(proof["omissions"]["changed_or_tied"].items()):
        include("omit " + k, t["changes"])
    rng.shuffle(cases)
    return cases


def assess(cases, responses):
    reference = json.loads((TASK / "tests/gt.json").read_bytes())
    owner = {r[0]: row[0] for row in reference for r in row[6]}
    stats = Counter()
    missed = []
    for i, (case, response) in enumerate(zip(cases, responses, strict=True), 1):
        design = case["designs"]
        answer = "".join(chr(65 + design.index(owner[k])) for k in case["cards"])
        msg = parse(response["text"])
        pred = msg.get("assign") if type(msg) is dict else None
        valid = type(pred) is str and Counter(pred) == Counter(answer)
        hits = sum(a == b for a, b in zip(answer, pred)) if valid else 0
        if not valid or answer != pred:
            missed.append(
                {"case": i, "test": case["test"], "pred": pred, "expected": answer}
            )
        stats["cases"] += 1
        stats["valid"] += int(valid)
        stats["photos"] += len(answer)
        stats["correct_photos"] += hits
        stats["exact"] += int(answer == pred)
        label = case["test"].split()[0]
        stats[label] += 1
        stats[label + "_correct"] += int(answer == pred)
    print(dict(stats), "MISSED", missed)
    return {"stats": stats, "missed": missed}


if __name__ == "__main__":
    record = json.loads((HERE / "contrasts.json").read_bytes())
    assert record["prompt"] == PROMPT and record["protocol"] == PLAN
    if len(sys.argv) > 2 and not sys.argv[1].startswith("--"):
        rows = json.loads(Path(sys.argv[1]).read_bytes())["rows"]
        restored = json.loads(Path(sys.argv[2]).read_bytes())
    else:
        from drawings import reconstruct
        from restore import recover

        rows = reconstruct(TASK / "environment/assets")
        restored = recover(TASK / "environment/assets")
    proof = audit(restored, omit=True)
    cases = contrasts(proof)
    assert cases == record["cases"]
    if "--images" in sys.argv:
        check_hashes(
            record["responses"],
            comparison_requests(
                rows, restored, TASK / "environment/assets", cases, prompt=prompt
            ),
        )
        print("All local comparison image and request digests reproduced")
    assert assess(cases, record["responses"]) == record["report"]
