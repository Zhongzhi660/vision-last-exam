"""A second route from loose pieces and 110 recorded visual readings to a submission.

The final union is a retrospective solvability check. There is no GT comparison
here. Run the scorer separately. No annotations or cached assignments are needed.
"""

import argparse
import json
from pathlib import Path

from catalogue import allocations, check_hashes, comparisons, restrict, score
from drawings import reconstruct
from photo_audit import review
from reading_inputs import HERE, TASK, comparison_requests, export
from recognize import spans
from reconcile import clusters, images
from restore import assemble, photos, recover
from vote_layout import run


def slim():
    def take(name, field):
        entries = json.loads((HERE / name).read_bytes())[field]
        return [{"input_sha256": d["input_sha256"], "text": d["text"]} for d in entries]

    return [
        take("catalogue.json", "catalogue"),
        take("catalogue.json", "comparisons"),
        take("reconciliation.json", "responses"),
    ]


def proposals(root, rows, restored, readings, verify):
    first, second, last = readings
    s, skipped = score(rows, restored, first)
    cases = comparisons(rows, restored, s)
    initial, invalid = allocations(rows, restored, s, cases, second)
    assert not skipped and not invalid
    layouts = run(rows, restored, first, cases, second)
    follow_up = clusters(rows, restored, first, layouts)
    decided, invalid = restrict(layouts["bonus6_penalty2"], follow_up, last)
    assert not invalid
    if verify:
        check_hashes(first, export(rows, restored, root))
        check_hashes(second, comparison_requests(rows, restored, root, cases))
        check_hashes(last, images(rows, restored, follow_up))
        print("Reproduced", sum(map(len, readings)), "input digests")
    balanced = [r for k, r in initial.items() if not k.startswith("first_")]
    return [
        [*initial.values(), *layouts.values(), decided],
        [*balanced, *layouts.values(), decided],
        [*layouts.values(), decided],
        [layouts["bonus6_penalty2"], decided],
    ]


def solve(readings, verify, sensitivity=False):
    root = TASK / "environment/assets"
    rows = reconstruct(root)
    restored = recover(root)
    predictions, *subsets = proposals(root, rows, restored, readings, verify)
    keys = sorted(restored)
    raw = photos(root)
    dims = {k: spans(assemble(raw, restored[k])) for k in keys}

    def audit(pool):
        links = {k: {r[k] for r in pool if r[k]} for k in keys}
        proof, groups = review([r[0] for r in rows], keys, links, dims, True)
        print(
            "Proposals",
            len(pool),
            "distinct links",
            sum(map(len, links.values())),
            "covers",
            proof["covers"],
            "minimum",
            proof["cost"],
            "gap",
            proof["gap"],
        )
        if proof["gap"] <= 0:
            raise ValueError("Tied optimum")
        return proof, groups

    proof, groups = audit(predictions)
    print(json.dumps(proof, indent=2))
    if sensitivity:
        for pool in subsets:
            _, alternative = audit(pool)
            assert groups == alternative
    return [r + [[restored[k] for k in groups[r[0]]]] for r in rows]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pack", action="store_true", help="only export the raw replies")
    cli.add_argument("--inputs", type=Path, help="read the raw replies from this file")
    cli.add_argument("--images", action="store_true", help="verify all input digests")
    cli.add_argument(
        "--sensitivity", action="store_true", help="compare smaller pools of readings"
    )
    args = cli.parse_args()
    records = json.loads(args.inputs.read_bytes()) if args.inputs else slim()
    result = records if args.pack else solve(records, args.images, args.sensitivity)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
