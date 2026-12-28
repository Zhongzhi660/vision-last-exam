"""Verify uniqueness for the pixel-based objective. No source page map or answer input."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
from assemble import SCALE, build, choose, sums
from drawings import ids, prepare
from profiles import fit, refine


def below(c, r, y, margin):
    """Check the dual inequality by a second implementation, without calling C++."""
    n = len(r)
    assert np.issubdtype(c.dtype, np.integer) and np.issubdtype(y.dtype, np.integer)
    assert np.all((c >= 0) & (c < 10**9)) and np.all(np.abs(y) < 10**9) and margin > 0
    assert np.array_equal(r[:, 0], np.arange(n))
    assert np.all(np.sort(r, axis=0) == np.arange(n)[:, None])
    assert np.all(sums(c, r) == y[np.arange(6), r].sum(1))
    pu, fv, sw, pf, ps, fs, uv, uw, vw = c
    # For fixed P and U, only F-S and V-W are still missing between the two lists.
    # They are nonnegative. Thus each test below only drops provably safe choices.
    a = pu - y[0, :, None] - y[3, None, :]
    b = fv - y[1, :, None] - y[4, None, :]
    d = sw - y[2, :, None] - y[5, None, :]
    min_b, min_d = b.min(), d.min()
    for p, u in zip(*np.where(a + min_b + min_d < margin)):
        threshold = margin - a[p, u]
        z = b + pf[p, :, None] + uv[u, None, :]
        t = d + ps[p, :, None] + uw[u, None, :]
        if z.min() + t.min() >= threshold:
            continue
        f, v = np.where(z + t.min() < threshold)
        s, w = np.where(t + z.min() < threshold)
        # Evaluate all surviving pairs, including the two height comparisons.
        table = (
            z[f, v][:, None] + t[s, w][None, :] + fs[f[:, None], s] + vw[v[:, None], w]
        )
        for i, j in zip(*np.where(table < threshold)):
            yield (p, f[i], s[j], u, v[i], w[j])


def check_all(c, r, y, margin):
    assert sorted(below(c, r, y, margin)) == list(map(tuple, r))


def verify_gap(c, r, y, margin, record):
    """Rule out alternatives as cheap as the best two-row swap.

    There are at most three changed rows under the bound on these instances.
    A changed triple with cost increase <= gap has a row with slack <= gap/3.
    Fix that row, keep all possible owners, and enumerate every completion.
    """
    gap = record["gap"]
    assert gap < 4 * margin
    if gap < 3 * margin:
        return 0
    n = len(r)
    owners = np.argsort(r, axis=0)
    masks = np.array([[False, *m] for m in product([False, True], repeat=5)])
    original = sums(c, r)
    trials = 0
    for row in below(c, r, y, gap // 3 + 1):
        fixed = np.array(row)
        source = set(owners[fixed, np.arange(6)].tolist())
        if len(source) == 1 or len(source) > 3:
            continue
        for q in [None] if len(source) == 3 else sorted(set(range(n)) - source):
            group = source if q is None else source | {q}
            left, right = sorted(group - {row[0]})
            block = r[[row[0], left, right]]
            remaining = np.stack(
                [
                    np.delete(block[:, j], np.where(block[:, j] == fixed[j])[0][0])
                    for j in range(6)
                ],
                axis=1,
            )
            b, d = remaining
            assert b[0] == left and d[0] == right
            b2, d2 = np.where(masks, d, b), np.where(masks, b, d)
            full = (b2 != r[left]).any(1) & (d2 != r[right]).any(1)
            total = sums(c, fixed[None])[0] + sums(c, b2) + sums(c, d2)
            assert np.all(total[full] > gap + original[block[:, 0]].sum())
            trials += int(full.sum())
    return trials


def exchanges(c, r):
    """Every assignment changing just two P-anchored groups is a nonempty subset swap."""
    n = len(r)
    i, j = np.triu_indices(n, 1)
    ref = sums(c, r)
    trials = []
    for mask in product([False, True], repeat=5):
        if not any(mask):
            continue
        change = np.array([False, *mask])
        first = np.where(change, r[j], r[i])
        second = np.where(change, r[i], r[j])
        delta = sums(c, first) + sums(c, second) - ref[i] - ref[j]
        k = delta.argmin()
        trials.append(
            (int(delta[k]), ids([first[k], second[k]]), int(np.sum(delta == delta[k])))
        )
    best = min(trials)
    return {
        "count": len(i) * len(trials),
        "gap": best[0],
        "runner_up_rows": best[1],
        "at_gap": sum(t[2] for t in trials if t[0] == best[0]),
    }


def bound(fn, c, r, cols):
    """Raise each selected edge slightly, absorb rounding in its unique plan card."""
    # Any exchange of two rows caps a uniform bonus at half its gap.
    max_bonus = exchanges(c, r)["gap"] // 2
    for factor in (0.9, 0.75, 0.55, 0.3, 0.15, 0.075, 0.02, 0.01):
        bonus = max(15, int(max_bonus * factor))
        try:
            test, cols, raw = choose(c, fn, cols, r, bonus)
        except ValueError as error:
            if "integral solution" not in str(error):
                raise
            continue
        if not np.array_equal(r, test):
            continue
        y = raw.reshape(6, len(r)).copy()
        y[0] += sums(c, r) - y[np.arange(6), r].sum(1)
        margin = bonus - 10
        check_all(c, r, y, margin)
        return int(margin), y
    raise ValueError("Did not obtain strict dual prices")


def verify(data):
    fn = build()
    c, a, k = data
    first, cols, _ = choose(c, fn)
    first_margin, first_dual = bound(fn, c, first, cols)
    first_alt = exchanges(c, first)
    assert first_alt["gap"] > 0
    estimates = fit(first, a, k)
    second = refine(c, first, estimates)
    r, cols, _ = choose(second, fn, cols)
    margin, dual = bound(fn, second, r, cols)
    alt = exchanges(second, r)
    assert alt["gap"] > 0
    for matrix, rows, weights, lower, record in [
        (c, first, first_dual, first_margin, first_alt),
        (second, r, dual, margin, alt),
    ]:
        record["checked_three_row_completions"] = verify_gap(
            matrix, rows, weights, lower, record
        )
        record["global_runner_up_proved"] = True
    print(
        "automatic",
        len(r),
        "changed",
        int(np.sum((r != first).any(1))),
        "objective",
        sums(second, r).sum(),
        "margin",
        margin,
        "next",
        alt,
    )
    return {
        "unit": 1 / SCALE,
        "integer_objective": int(sums(second, r).sum()),
        "rows": ids(r),
        "first_rows": ids(first),
        "first_stage": {
            "integer_objective": int(sums(c, first).sum()),
            "minimum_slack_per_changed_row": first_margin,
            "dual_weights": first_dual.tolist(),
            "two_row_exchanges": first_alt,
        },
        "minimum_slack_per_changed_row": margin,
        "all_possible_rows": len(r) ** 6,
        "dual_weights": dual.tolist(),
        "two_row_exchanges": alt,
    }


if __name__ == "__main__":
    data = prepare(
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "environment" / "assets"
    )
    proof = verify(data)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(proof, indent=2) + "\n")
