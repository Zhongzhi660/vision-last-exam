"""Audit the picture assignment, its closest competitors and trait sensitivity."""

import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2 as cv

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "solution"))
from recognize import alternatives, components, layout, observations, spans
from restore import assemble, photos, recover


def count(group, keys, edges):
    # A path through the DP adds one labelled photograph, not a numbered slot.
    options = [
        sorted(group.index(p) for p in edges[k].intersection(group)) for k in keys
    ]
    options.sort(key=lambda z: (len(z), z))

    @lru_cache(None)
    def add(capacity):
        if not sum(capacity):
            return 1
        k = len(options) - sum(capacity)
        total = 0
        for i in options[k]:
            if capacity[i]:
                remain = list(capacity)
                remain[i] -= 1
                total += add(tuple(remain))
        return total

    return add((4,) * len(group))


def by_photo(groups):
    return {k: p for p, q in groups.items() for k in q}


def review(planes, pictures, edges, dims, explain):
    blocks = {}
    groups = {}
    total = 0
    ways = 1
    gaps = []
    for group, keys in components(planes, pictures, edges):
        top = alternatives(group, keys, edges, dims)
        cost, mapping = top[0]
        total += cost
        groups.update(mapping)
        if len(top) > 1:
            gap = top[1][0] - cost
            gaps.append(gap)
            if explain:
                a, b = by_photo(mapping), by_photo(top[1][1])
                n = count(group, keys, edges)
                ways *= n
                blocks[" ".join(group)] = {
                    "covers": n,
                    "best": cost,
                    "next": top[1][0],
                    "moves": {k: [a[k], b[k]] for k in sorted(keys) if a[k] != b[k]},
                }
    return {"covers": ways, "cost": total, "gap": min(gaps), "blocks": blocks}, groups


def sensitivity(planes, pictures, traits, edges, dims, result):
    # Enlarging the candidates for one photo can only affect the connected
    # component containing it. Check every single omitted photo requirement.
    unchanged = no_cycle = 0
    differences = {}
    owners = by_photo(result)
    for k in pictures:
        for t in sorted(traits[k]):
            add = {p for p in planes if traits[k] - {t} <= traits[p]} - edges[k]
            if not add:
                unchanged += 1
                continue
            expanded = {**edges, k: edges[k] | add}
            group, keys = next(
                (g, q) for g, q in components(planes, pictures, expanded) if k in q
            )
            if not set(group).intersection(add):
                no_cycle += 1
                continue
            original = sum(layout(result[p], dims) for p in group)
            top = alternatives(group, keys, expanded, dims)
            for cost, assignment in top:
                new = by_photo(assignment)
                if cost <= original and new[k] in add:
                    differences[k + " " + t] = {
                        "gap": cost - original,
                        "changes": {
                            x: [owners[x], new[x]]
                            for x in sorted(keys)
                            if new[x] != owners[x]
                        },
                    }
                    break
    return {
        "trials": sum(len(traits[k]) for k in pictures),
        "no_new_links": unchanged,
        "no_added_cycle": no_cycle,
        "changed_or_tied": differences,
    }


def audit(restored, omit=False):
    root = TASK / "environment/assets"
    pieces = photos(root)
    traits = observations()
    pictures = sorted(restored)
    planes = sorted(k for k in traits if k.startswith("P"))
    lexicon = Counter(t for p in planes for t in traits[p])
    assert all(lexicon[t] >= 2 for k in pictures for t in traits[k])
    edges = {k: {p for p in planes if traits[k] <= traits[p]} for k in pictures}
    dims = {}
    tight = {}
    for k in pictures:
        img = assemble(pieces, restored[k])
        dims[k] = spans(img)
        tight[k] = cv.boundingRect(255 - img)[2:]
    proof, result = review(planes, pictures, edges, dims, True)
    assert proof["gap"] > 0
    proof.update(
        links=sum(map(len, edges.values())),
        singletons=sum(len(a) == 1 for a in edges.values()),
        traits=len(lexicon),
    )
    print(json.dumps(proof, indent=2), flush=True)
    tests = {}
    for mode, size in [
        ("tight", tight),
        ("half width cost", {k: (w, 2 * h) for k, (w, h) in dims.items()}),
        ("twice width cost", {k: (2 * w, h) for k, (w, h) in dims.items()}),
    ]:
        alternative, groups = review(planes, pictures, edges, size, False)
        changed = [p for p in planes if result[p] != groups[p]]
        tests[mode] = {"changed": changed, "gap": alternative["gap"]}
        print(mode, tests[mode], flush=True)
    proof["checks"] = tests
    if omit:
        variations = sensitivity(planes, pictures, traits, edges, dims, result)
        print(
            "Single requirement omissions",
            variations["trials"],
            "changed or tied",
            len(variations["changed_or_tied"]),
            flush=True,
        )
        proof["omissions"] = variations
    # Compare to the source after completing the assignment and diagnostics.
    truth = json.loads((TASK / "tests/gt.json").read_bytes())
    assert result == {r[0]: tuple(x[0] for x in r[6]) for r in truth}
    return proof


if __name__ == "__main__":
    cv.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "restored", nargs="?", type=Path, help="Output from seams.py --save"
    )
    cli.add_argument(
        "--omit", action="store_true", help="Test each individual photo requirement"
    )
    cli.add_argument(
        "--json", type=Path, help="Write the numerical report to this file"
    )
    options = cli.parse_args()
    restored = (
        json.loads(options.restored.read_bytes())
        if options.restored
        else recover(TASK / "environment/assets")
    )
    proof = audit(restored, options.omit)
    if options.json:
        options.json.write_text(json.dumps(proof, indent=2) + "\n")
