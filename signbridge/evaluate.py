"""End-to-end evaluation. Four experiments, each answering one question the original report could not:

 E1  protocol gap     : same models, random split vs contiguous-block vs signer-group split; raw vs invariant features
 E2  robustness       : accuracy under single nuisance factors (roll, distance, tracking noise, anatomy, mirror, ...)
 E3  signer calibration: accuracy vs number of calibration frames per letter from an unseen signer
 E4  word decoding    : CER of raw letters vs lexicon decoder (incl. out-of-vocabulary names) on realistic slot posteriors

Run on the real CSV:   python -m signbridge.evaluate --csv data/isl_landmarks.csv
Smoke test (synthetic): python -m signbridge.evaluate --synthetic --quick
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from .data import (load_csv, make_synthetic, random_split, block_split, group_split, LETTERS)
from .features import (legacy_to_hands, invariant_features, augment, hands_to_legacy, TRAIN_AUG, PERTURBATIONS)
from .models import make_sklearn, fit_timed, full_proba
from .calibrate import SignerCalibrator
from .decoder import Slot, LexiconDecoder, load_lexicon, cer, DecoderConfig


def _prep(d):
    if "hands" in d:
        return d["hands"], d["present"]
    return legacy_to_hands(d["X"], d["layout"])


def _expand_aug(H, P, y, rng, copies):
    Hs, Ps, ys = [H], [P], [y]
    for _ in range(copies):
        h2, p2 = augment(H, P, rng, TRAIN_AUG)
        Hs.append(h2); Ps.append(p2); ys.append(y)
    return np.concatenate(Hs), np.concatenate(Ps), np.concatenate(ys)


def e1_protocols(d, H, P, models, seed, fast, max_train):
    X, y = d["X"], d["y"]
    F = invariant_features(H, P)
    splits = {"random": random_split(y, seed), "block": block_split(y, d["order"], seed=seed)}
    if d.get("groups") is not None:
        splits["signer-group"] = group_split(d["groups"], y, seed)
    rows = []
    for proto, (tr, va, te) in splits.items():
        tr = tr[:max_train] if max_train and len(tr) > max_train else tr
        for fname, M in (("raw-127", X), ("invariant-191", F)):
            for m in models:
                clf = make_sklearn(m, seed, fast)
                t = fit_timed(clf, M[tr], y[tr])
                pred = clf.predict(M[te])
                rows.append(dict(protocol=proto, features=fname, model=m, n_train=len(tr), n_test=len(te),
                                 test_acc=round(float((pred == y[te]).mean()) * 100, 2),
                                 macro_f1=round(float(f1_score(y[te], pred, average="macro")) * 100, 2),
                                 train_s=round(t, 1)))
                print("E1", rows[-1], flush=True)
    return rows


def _train_pair(d, H, P, y, tr, seed, fast, model="svm", copies=2, max_train=None):
    """Returns (raw_clf, inv_clf, inv_aug_clf)."""
    rng = np.random.default_rng(seed)
    tr = tr[:max_train] if max_train and len(tr) > max_train else tr
    raw = make_sklearn(model, seed, fast).fit(d["X"][tr], y[tr])
    inv = make_sklearn(model, seed, fast).fit(invariant_features(H[tr], P[tr]), y[tr])
    Ha, Pa, ya = _expand_aug(H[tr], P[tr], y[tr], rng, copies)
    aug = make_sklearn(model, seed, fast).fit(invariant_features(Ha, Pa), ya)
    return raw, inv, aug


def e2_robustness(d, H, P, y, tr, te, clfs, seed):
    raw, inv, aug = clfs
    rng = np.random.default_rng(seed + 1)
    rows = []
    for name, cfg in PERTURBATIONS.items():
        H2, P2 = augment(H[te], P[te], rng, cfg)
        Xr = hands_to_legacy(H2, P2, d["layout"])
        Fi = invariant_features(H2, P2)
        acc = lambda c, M: round(float((c.predict(M) == y[te]).mean()) * 100, 2)
        rows.append(dict(perturbation=name, raw_127=acc(raw, Xr), invariant=acc(inv, Fi), invariant_plus_aug=acc(aug, Fi)))
        print("E2", rows[-1], flush=True)
    return rows


def e3_calibration(H, P, y, groups, tr, te, base, seed, shots=(0, 1, 3, 5, 10)):
    rng = np.random.default_rng(seed + 2)
    Ftr = invariant_features(H[tr], P[tr])
    Fte = invariant_features(H[te], P[te])
    rows = []
    for k in shots:
        accs = {"no_calibration": [], "mean_shift_only": [], "shift_plus_prototypes": []}
        for rep in range(5 if k else 1):
            cal_idx, ev_idx = [], []
            for c in np.unique(y[te]):
                idx = rng.permutation(np.where(y[te] == c)[0])
                cal_idx += list(idx[:k]); ev_idx += list(idx[k:])
            ev_idx, cal_idx = np.array(ev_idx), np.array(cal_idx, int)
            ytrue = y[te][ev_idx]
            accs["no_calibration"].append((base.predict(Fte[ev_idx]) == ytrue).mean())
            if k == 0:
                accs["mean_shift_only"].append(accs["no_calibration"][-1]); accs["shift_plus_prototypes"].append(accs["no_calibration"][-1])
                continue
            for name, alpha in (("mean_shift_only", 0.0), ("shift_plus_prototypes", 0.5)):
                cal = SignerCalibrator.from_training(base, Ftr, y[tr], alpha=alpha).fit(Fte[cal_idx], y[te][cal_idx])
                accs[name].append((cal.predict(Fte[ev_idx]) == ytrue).mean())
        rows.append(dict(shots_per_letter=k, **{n: round(100 * float(np.mean(v)), 2) for n, v in accs.items()}))
        print("E3", rows[-1], flush=True)
    return rows


def e4_decoding(H, P, y, te, clf, lexicon_path, seed, n_words=300):
    rng = np.random.default_rng(seed + 3)
    full = load_lexicon(lexicon_path)
    words = sorted(full)
    oov = set(rng.choice(words, max(1, len(words) // 5), replace=False))
    known = {w: lp for w, lp in full.items() if w not in oov}
    F = invariant_features(H[te], P[te])
    probs = full_proba(clf, F)
    pools = {c: np.where(y[te] == c)[0] for c in range(26)}
    dec = LexiconDecoder(known, DecoderConfig())
    out = {k: [] for k in ("ref", "raw", "decoded", "is_oov")}
    for _ in range(n_words):
        w = words[rng.integers(len(words))]
        slots = []
        for ch in w:
            c = ord(ch) - 65
            if not len(pools[c]): continue
            if rng.random() < 0.03: continue                                   # dropped letter
            slots.append(Slot(0.0, probs[rng.choice(pools[c])]))
            if rng.random() < 0.03:                                            # spurious commit
                slots.append(Slot(0.0, probs[rng.integers(len(probs))]))
        if not slots: continue
        cands = dec.decode(slots)
        out["ref"].append(w); out["raw"].append("".join(s.letter for s in slots))
        out["decoded"].append(cands[0].word); out["is_oov"].append(w in oov)
    ref, raw, dcd, isoov = out["ref"], out["raw"], out["decoded"], np.array(out["is_oov"])
    sel = lambda a, m: [x for x, k in zip(a, m) if k]
    res = dict(n_words=len(ref), oov_fraction=round(float(isoov.mean()), 2),
               cer_raw=round(100 * cer(ref, raw), 2), cer_decoded=round(100 * cer(ref, dcd), 2),
               cer_raw_invocab=round(100 * cer(sel(ref, ~isoov), sel(raw, ~isoov)), 2),
               cer_decoded_invocab=round(100 * cer(sel(ref, ~isoov), sel(dcd, ~isoov)), 2),
               cer_raw_oov=round(100 * cer(sel(ref, isoov), sel(raw, isoov)), 2) if isoov.any() else None,
               cer_decoded_oov=round(100 * cer(sel(ref, isoov), sel(dcd, isoov)), 2) if isoov.any() else None,
               word_acc_raw=round(100 * float(np.mean([a == b for a, b in zip(ref, raw)])), 2),
               word_acc_decoded=round(100 * float(np.mean([a == b for a, b in zip(ref, dcd)])), 2))
    print("E4", res, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--layout", default="interleaved")
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--lexicon", default="data/lexicon_in.txt"); ap.add_argument("--out", default="results/eval.json")
    a = ap.parse_args()
    if a.synthetic:
        d = make_synthetic(n_per_class=48, n_signers=6 if not a.quick else 5, seed=a.seed)
        tag = "SYNTHETIC SMOKE TEST - numbers say nothing about real ISL"
    else:
        d = load_csv(a.csv, a.layout); tag = f"real data: {a.csv}"
    H, P = _prep(d)
    y = d["y"]
    print(tag, "| rows:", len(y), flush=True)
    models = ["svm", "rf"] if a.quick else ["svm", "rf", "mlp", "knn"]
    t0 = time.time()
    res = {"dataset": tag, "n_rows": int(len(y)), "has_groups": d.get("groups") is not None}
    res["E1_protocols"] = e1_protocols(d, H, P, models, a.seed, a.quick, a.max_train)
    # E2-E4 train on the strictest available protocol (group > block)
    tr, va, te = group_split(d["groups"], y, a.seed) if d.get("groups") is not None else block_split(y, d["order"], seed=a.seed)
    res["E2_train_protocol"] = "signer-group" if d.get("groups") is not None else "block"
    clfs = _train_pair(d, H, P, y, tr, a.seed, a.quick, max_train=a.max_train)
    res["E2_robustness"] = e2_robustness(d, H, P, y, tr, te, clfs, a.seed)
    res["E3_calibration"] = e3_calibration(H, P, y, d.get("groups"), tr, te, clfs[2], a.seed)
    res["E4_decoding"] = e4_decoding(H, P, y, te, clfs[2], a.lexicon, a.seed)
    res["runtime_s"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
