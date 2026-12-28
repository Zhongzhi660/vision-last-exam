"""Secondary test of photo recognition using blind votes and page measurements only."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from catalogue import restrict, score
from reading_inputs import HERE, TASK
from recognize import spans
from restore import assemble, photos
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    linear_sum_assignment,
    linprog,
    milp,
)
from scipy.sparse import csc_matrix


def penalty(dims, quartets):
    w, h = dims[quartets].transpose((2, 1, 0))

    def loss(d):
        return np.log1p((d / 8) ** 2)

    def cost(i, j, k, l):
        return loss(w[i] - w[j]) + loss(w[k] - w[l]) + loss(h[i] + h[j] - h[k] - h[l])

    return np.minimum.reduce([cost(0, 1, 2, 3), cost(0, 2, 1, 3), cost(0, 3, 1, 2)])


def options(allowed, dims):
    ans = []
    for possible in allowed.T:
        q = np.array(
            list(itertools.combinations(np.flatnonzero(possible), 4)), dtype=np.int32
        ).reshape(-1, 4)
        ans.append((q, penalty(dims, q)))
    return ans


def reduced(scores, allowed):
    # A feasible vote-maximizing assignment also supplies a lower bound and
    # a way to remove provably expensive groups before integer optimization.
    loss = np.where(allowed, scores.max(1, keepdims=True) - scores, 10**6)
    idx, perm = linear_sum_assignment(np.repeat(loss, 4, axis=1))
    p = perm // 4
    if not allowed[idx, p].all():
        return None, None
    v = np.zeros(scores.shape[1], int)
    for _ in range(len(v) + 1):
        u = loss[idx, p] - v[p]
        new = (loss - u[:, None]).min(axis=0)
        if np.array_equal(new, v):
            break
        v = new
    rc = loss - u[:, None] - v
    assert rc.min() == 0 and not rc[idx, p].any()
    return rc, p


def incidence(idx, q, p, n_photos, n_total):
    contacts = np.column_stack((q[idx], p[idx] + n_photos)).ravel()
    return csc_matrix(
        (
            np.ones(len(contacts)),
            contacts,
            np.arange(0, len(contacts) + 1, 5, dtype=np.int32),
        ),
        shape=(n_total, len(idx)),
    )


def joint(keys, rows, blocks, rc, initial, dims, alpha):
    if rc is None:
        return None
    n = len(keys)
    m = n + len(rows)
    q = np.vstack([b[0] for b in blocks])
    p = np.repeat(np.arange(len(rows), dtype=np.int32), [len(b[0]) for b in blocks])
    c = rc[q, p[:, None]].sum(1) + alpha * np.concatenate([d for _, d in blocks])
    # First allow the feasible seed and the cheapest few columns for each
    # design. The LP of this restricted problem suggests useful prices.
    take = (initial[q] == p[:, None]).all(1)
    assert take.sum() == len(rows)
    boundary = np.cumsum([0] + [len(t) for t, _ in blocks])
    blocks_at = [slice(a, b) for a, b in itertools.pairwise(boundary)]

    def add(s, cost, k):
        if len(cost) <= k:
            take[s] = True
        else:
            take[s][np.argpartition(cost, k - 1)[:k]] = True

    for s in blocks_at:
        add(s, c[s], 20)
    for _ in range(15):
        idx = np.flatnonzero(take)
        lp = linprog(
            c[idx], A_eq=incidence(idx, q, p, n, m), b_eq=np.ones(m), method="highs"
        )
        assert lp.success
        u = lp.eqlin.marginals[:n]
        v = lp.eqlin.marginals[n:]
        slack = c - u[q].sum(1) - v[p]
        if slack.min() > -1e-7:
            break
        for s in blocks_at:
            if slack[s].min() < -1e-7:
                add(s, slack[s], 8)

    def integer(idx):
        a = incidence(idx, q, p, n, m)
        r = milp(
            c[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, 1, 1),
            options={"mip_rel_gap": 0, "time_limit": 300},
        )
        if not r.success:
            raise RuntimeError(r.message)
        use = r.x > 0.5
        assert np.all(a @ use.astype(float) == 1)
        return idx[use]

    # Correct the prices of each design using ALL proposed quartets. This
    # gives a global lower bound even if column generation stopped early.
    v = v + np.minimum.reduceat(slack, boundary[:-1])
    excess = c - u[q].sum(1) - v[p]
    assert excess.min() >= -1e-7
    lower = u.sum() + v.sum()
    seed = integer(np.flatnonzero(take))
    upper = c[seed].sum()
    assert lower <= upper + 1e-6
    # No improving or tied cover can contain a group whose excess alone
    # exceeds the total available slack. Include all numerically close ties.
    candidates = np.flatnonzero(excess <= upper - lower + 1e-6)
    assert np.isin(seed, candidates).all()
    selected = integer(candidates)
    assert c[selected].sum() <= upper + 1e-6
    print(
        "factor",
        alpha,
        "retained",
        len(candidates),
        "lower",
        round(lower, 5),
        "upper",
        round(upper, 5),
        "optimal",
        round(c[selected].sum(), 5),
        flush=True,
    )
    return {
        keys[k]: rows[d][0]
        for d, quartet in zip(p[selected], q[selected])
        for k in quartet
    }


def run(rows, restored, catalogue, cases, checks):
    s, _ = score(rows, restored, catalogue)
    votes = s.sum(0)
    keys = sorted(restored)
    raw = photos(TASK / "environment/assets")
    dims = np.array([spans(assemble(raw, restored[k])) for k in keys])
    assignments, _ = restrict({}, cases, checks)
    bonus = np.zeros(votes.shape, int)
    for k, p in assignments.items():
        bonus[keys.index(k), int(p[1:]) - 1] = 1
    allowed = (votes + bonus) > 0
    blocks = options(allowed, dims)
    print(
        "available photo-design links",
        allowed.sum(),
        "allowed quartets",
        sum(len(q) for q, _ in blocks),
        flush=True,
    )
    predictions = {}
    for weight in (0, 6, 12):
        print("restricted vote weight", weight, flush=True)
        rc, initial = reduced(votes + weight * bonus, allowed)
        for alpha in (1, 2, 4):
            predictions[f"bonus{weight}_penalty{alpha}"] = joint(
                keys, rows, blocks, rc, initial, dims, alpha
            )
    return predictions


def evaluate(predictions):
    source = json.loads((TASK / "tests/gt.json").read_bytes())
    owner = {p[0]: r[0] for r in source for p in r[6]}
    for key, items in predictions.items():
        if items is None:
            print(key, "no feasible assignment")
            continue
        errors = [k for k in sorted(owner) if items[k] != owner[k]]
        print(key, len(owner) - len(errors), "correct. Mismatches", *errors)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        rows = json.loads(Path(sys.argv[1]).read_bytes())["rows"]
        restored = json.loads(Path(sys.argv[2]).read_bytes())
    else:
        from drawings import reconstruct
        from restore import recover

        rows = reconstruct(TASK / "environment/assets")
        restored = recover(TASK / "environment/assets")
    record = json.loads((HERE / "catalogue.json").read_bytes())
    result = run(
        rows, restored, record["catalogue"], record["cases"], record["comparisons"]
    )
    assert result == json.loads((HERE / "vote_layout.json").read_bytes())["predictions"]
    evaluate(result)
