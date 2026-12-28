"""Recheck the components where vote-based layout and independent readings disagree."""

import json
import random
import sys
from pathlib import Path

from catalogue import check_hashes, report, restrict, score
from reading_inputs import CHECK, HERE, TASK, comparison_requests
from recognize import spans
from restore import assemble, photos

INSTRUCTIONS = """
The photographs of each design originally filled one page in two columns of two. Within each column the widths often agree closely, and the total heights of the two columns are often similar. There are exceptions, so use these measurements together with visual identification. Images on your screen have been resized. Width and height in original pixels follow in picture order.
"""


def clusters(rows, restored, catalogue, layouts):
    keys = sorted(restored)
    scores, _ = score(rows, restored, catalogue)
    components = {row[0]: {row[0]} for row in rows}
    for k, (a, b) in zip(keys, scores.transpose(1, 0, 2)):
        choices = {r[k] for r in layouts.values()}
        if a.max() and b.max() and a.argmax() == b.argmax():
            choices.add(rows[a.argmax()][0])
        linked = set.union(*(components[d] for d in choices))
        for d in linked:
            components[d] = linked
    rng = random.Random(470124)
    groups = sorted({tuple(sorted(g)) for g in components.values() if len(g) > 1})
    out = []
    for g in groups:
        labels = list(g)
        cards = [k for k in keys if layouts["bonus6_penalty2"][k] in g]
        assert len(cards) == 4 * len(labels)
        assert all(r[k] in g for r in layouts.values() for k in cards)
        rng.shuffle(labels)
        rng.shuffle(cards)
        out.append({"designs": labels, "cards": cards})
    rng.shuffle(out)
    return out


def images(rows, restored, cases, dest=None):
    root = TASK / "environment/assets"
    raw = photos(root)
    size = {
        k: spans(assemble(raw, restored[k])) for case in cases for k in case["cards"]
    }

    def prompt(case):
        return (
            CHECK
            + INSTRUCTIONS
            + "\n".join(
                f"Picture {j} {size[k][0]} by {size[k][1]}"
                for j, k in enumerate(case["cards"], 1)
            )
        )

    return comparison_requests(rows, restored, root, cases, dest, prompt)


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_bytes())["rows"]
    restored = json.loads(Path(sys.argv[2]).read_bytes())
    record = json.loads((HERE / "reconciliation.json").read_bytes())
    readings = json.loads((HERE / "catalogue.json").read_bytes())["catalogue"]
    layouts = json.loads((HERE / "vote_layout.json").read_bytes())["predictions"]
    cases = clusters(rows, restored, readings, layouts)
    assert cases == record["cases"]
    if "--images" in sys.argv:
        check_hashes(record["responses"], images(rows, restored, cases))
    result, invalid = restrict(layouts["bonus6_penalty2"], cases, record["responses"])
    assert result == record["prediction"]
    print(
        "Cases",
        len(cases),
        "comparisons",
        sum(len(c["cards"]) for c in cases),
        "skipped",
        invalid,
    )
    report({"reconciled": result}, rows, restored)
