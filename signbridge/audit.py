"""Leakage audit: is a random-split accuracy trustworthy for this dataset?

Four cheap, model-free checks:
 1. 1-NN accuracy under a random split vs a contiguous-block split (memorisation gap).
 2. Nearest-neighbour distance quantiles test->train (near-duplicate rate).
 3. Row-order autocorrelation: are consecutive same-class rows much closer than random same-class pairs?
    If yes, rows are in capture order and block splits are a meaningful proxy for session/signer splits.
 4. If a signer/session column exists, group-split 1-NN accuracy.
"""
from __future__ import annotations
import json
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .data import random_split, block_split, group_split
from .features import legacy_to_hands, invariant_features


def _nn_acc(F, y, tr, te):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    nn = NearestNeighbors(n_neighbors=1).fit((F[tr] - mu) / sd)
    d, i = nn.kneighbors((F[te] - mu) / sd)
    return float((y[tr][i[:, 0]] == y[te]).mean()), d[:, 0]


def order_autocorrelation(F, y, order, n_pairs=4000, seed=0):
    """median(dist consecutive same-class rows) / median(dist random same-class rows). <<1 => capture-ordered."""
    rng = np.random.default_rng(seed)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Z = (F - mu) / sd
    cons, rand = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = idx[np.argsort(order[idx], kind="stable")]
        if len(idx) < 3:
            continue
        cons.append(np.linalg.norm(Z[idx[1:]] - Z[idx[:-1]], axis=1))
        a, b = rng.choice(idx, 200), rng.choice(idx, 200)
        rand.append(np.linalg.norm(Z[a] - Z[b], axis=1))
    return float(np.median(np.concatenate(cons)) / (np.median(np.concatenate(rand)) + 1e-9))


def run_audit(data: dict, seed: int = 42, max_n: int = 30000) -> dict:
    rng = np.random.default_rng(seed)
    n = len(data["y"])
    sel = np.sort(rng.choice(n, min(n, max_n), replace=False)) if n > max_n else np.arange(n)
    y, order = data["y"][sel], data["order"][sel]
    hands, pres = legacy_to_hands(data["X"][sel], data["layout"])
    F = invariant_features(hands, pres)
    out = {"n_rows": int(n), "n_used": int(len(sel))}
    tr, _, te = random_split(y, seed)
    acc_r, d_r = _nn_acc(F, y, tr, te)
    out["1nn_acc_random_split"] = round(acc_r, 4)
    out["nn_dist_test_to_train_quantiles"] = {q: round(float(np.quantile(d_r, q / 100)), 4) for q in (5, 25, 50, 75, 95)}
    out["order_autocorr_ratio"] = round(order_autocorrelation(F, y, order), 3)
    tr, _, te = block_split(y, order, seed=seed)
    acc_b, d_b = _nn_acc(F, y, tr, te)
    out["1nn_acc_block_split"] = round(acc_b, 4)
    out["nn_dist_block_median"] = round(float(np.median(d_b)), 4)
    out["memorisation_gap_pts"] = round(100 * (acc_r - acc_b), 2)
    if data.get("groups") is not None:
        g = np.asarray(data["groups"])[sel]
        tr, _, te = group_split(g, y, seed)
        out["n_groups"] = int(len(np.unique(g)))
        out["1nn_acc_group_split"] = round(_nn_acc(F, y, tr, te)[0], 4)
    r = out["order_autocorr_ratio"]
    out["verdict"] = (
        ("Rows look capture-ordered (consecutive frames are near-duplicates); random-split accuracy is inflated by "
         "frame leakage. Use block/group splits." if r < 0.6 else
         "No strong row-order structure; block splits are only weakly informative. Obtain signer/session labels.")
        + (" Large memorisation gap." if out["memorisation_gap_pts"] > 2 else ""))
    return out


def main():
    import argparse
    from .data import load_csv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True); ap.add_argument("--layout", default="interleaved")
    ap.add_argument("--out", default="results/audit.json")
    a = ap.parse_args()
    res = run_audit(load_csv(a.csv, a.layout))
    print(json.dumps(res, indent=2))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
