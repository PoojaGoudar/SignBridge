"""Train the production recogniser with leakage-aware protocol selection, save model + KB + calibration stats.

  python -m signbridge.train --csv data/isl_landmarks.csv --arch svm --protocol block
  python -m signbridge.train --csv data/isl_landmarks.csv --arch transformer --epochs 60      # uses the GPU
  python -m signbridge.train --synthetic --arch svm                                           # smoke test
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from .data import load_csv, make_synthetic, random_split, block_split, group_split
from .features import legacy_to_hands, invariant_features, augment, TRAIN_AUG
from .models import make_sklearn, fit_timed
from .coach import build_kb, save_kb
from .calibrate import save_source_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--layout", default="interleaved"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--arch", default="svm", choices=["svm", "rf", "mlp", "transformer", "mlp_torch"])
    ap.add_argument("--protocol", default="auto", choices=["auto", "random", "block", "group"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--aug-copies", type=int, default=2)
    ap.add_argument("--final", action="store_true", help="after reporting held-out metrics, refit on ALL rows for deployment")
    ap.add_argument("--out", default="trained_models"); ap.add_argument("--kb", default="knowledge_base/isl_alphabet.json")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    d = make_synthetic(n_per_class=48, n_signers=6, seed=a.seed) if a.synthetic else load_csv(a.csv, a.layout)
    H, P = (d["hands"], d["present"]) if "hands" in d else legacy_to_hands(d["X"], d["layout"])
    y = d["y"]
    proto = a.protocol if a.protocol != "auto" else ("group" if d.get("groups") is not None else "block")
    tr, va, te = {"random": lambda: random_split(y, a.seed), "block": lambda: block_split(y, d["order"], seed=a.seed),
                  "group": lambda: group_split(d["groups"], y, a.seed)}[proto]()
    print(f"protocol={proto} train={len(tr)} val={len(va)} test={len(te)}", flush=True)
    rng = np.random.default_rng(a.seed)
    arch = a.arch
    t0 = time.perf_counter()
    if arch in ("transformer", "mlp_torch"):
        from .torch_models import TorchClassifier, device_report
        print(json.dumps(device_report(), default=str))
        model = TorchClassifier("transformer" if arch == "transformer" else "mlp", epochs=a.epochs, seed=a.seed)
        model.fit(H[tr], P[tr], y[tr], val=(H[va], P[va], y[va]))
    else:
        Hs, Ps, ys = [H[tr]], [P[tr]], [y[tr]]
        for _ in range(a.aug_copies):
            h2, p2 = augment(H[tr], P[tr], rng, TRAIN_AUG); Hs.append(h2); Ps.append(p2); ys.append(y[tr])
        model = make_sklearn(arch, a.seed)
        fit_timed(model, invariant_features(np.concatenate(Hs), np.concatenate(Ps)), np.concatenate(ys))
    train_s = time.perf_counter() - t0
    Fte, Fva = invariant_features(H[te], P[te]), invariant_features(H[va], P[va])
    pred = model.predict(Fte)
    metrics = {"val_acc": round(float((model.predict(Fva) == y[va]).mean()) * 100, 2),
               "test_acc": round(float((pred == y[te]).mean()) * 100, 2),
               "test_macro_f1": round(float(f1_score(y[te], pred, average="macro")) * 100, 2),
               "train_s": round(train_s, 1), "protocol": proto}
    print(metrics)
    if a.final:
        idx = np.arange(len(y)); Hs, Ps, ys = [H], [P], [y]
        for _ in range(a.aug_copies):
            h2, p2 = augment(H, P, rng, TRAIN_AUG); Hs.append(h2); Ps.append(p2); ys.append(y)
        if arch in ("transformer", "mlp_torch"):
            model.fit(H, P, y, val=(H[va], P[va], y[va]), verbose=False)
        else:
            model = make_sklearn(arch, a.seed); model.fit(invariant_features(np.concatenate(Hs), np.concatenate(Ps)), np.concatenate(ys))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if arch in ("transformer", "mlp_torch"):
        model.save(out / "model.pt")
    else:
        import joblib; joblib.dump(model, out / "model.joblib")
    meta = {"arch": arch, "features": "invariant-191", "layout": d["layout"], "metrics": metrics,
            "trained_on": "synthetic" if a.synthetic else str(a.csv), "refit_on_all": bool(a.final),
            "warning": "Held-out metrics above use the stated protocol; they are NOT signer-independent unless protocol=group."}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    save_source_stats(out / "source_stats.npz", invariant_features(H[tr], P[tr]), y[tr])
    save_kb(build_kb(H, P, y), a.kb)
    print("saved model ->", out, "| knowledge base ->", a.kb)


if __name__ == "__main__":
    main()
