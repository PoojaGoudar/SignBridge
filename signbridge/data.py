"""Dataset loading, evaluation splits (random / contiguous-block / group), and a synthetic generator.

The synthetic generator exists ONLY so the full pipeline can be smoke-tested without the real CSV.
Numbers obtained on it say nothing about real ISL performance.
"""
from __future__ import annotations
import string
from pathlib import Path
import numpy as np
import pandas as pd
from .features import LEGACY_DIM, FINGER_IDX, FINGERS, hands_to_legacy

LETTERS = list(string.ascii_uppercase)
LABEL_COLS = ["label", "letter", "target", "class", "y", "sign", "character"]
GROUP_COLS = ["signer", "signer_id", "subject", "session", "video", "participant", "group"]


# ------------------------------------------------------------------ loading
def load_csv(path, layout: str = "interleaved"):
    """Return dict(X(n,127), y(n,) int 0..25, groups(n,) or None, order(n,), layout)."""
    df = pd.read_csv(path)
    cols_l = {c.lower(): c for c in df.columns}
    label_col = next((cols_l[c] for c in LABEL_COLS if c in cols_l), None)
    if label_col is None:
        label_col = df.columns[-1]
    group_col = next((cols_l[c] for c in GROUP_COLS if c in cols_l), None)
    raw_y = df[label_col]
    if raw_y.dtype == object:
        y = raw_y.astype(str).str.strip().str.upper().map({l: i for i, l in enumerate(LETTERS)})
        if y.isna().any():
            raise ValueError("labels must be letters A-Z or integers 0-25")
        y = y.to_numpy(int)
    else:
        y = raw_y.to_numpy(int)
    feat = df.drop(columns=[c for c in [label_col, group_col] if c is not None]).select_dtypes("number")
    if feat.shape[1] != LEGACY_DIM:
        raise ValueError(f"expected {LEGACY_DIM} numeric feature columns, found {feat.shape[1]}: {list(feat.columns)[:5]}...")
    return dict(X=feat.to_numpy(float), y=y, groups=None if group_col is None else df[group_col].to_numpy(),
                order=np.arange(len(df)), layout=layout, label_col=label_col, group_col=group_col)


# ------------------------------------------------------------------ splits
def random_split(y, seed=42, fr=(0.70, 0.15, 0.15)):
    """Stratified random split over samples (what the original report used)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=fr[1] + fr[2], stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=fr[2] / (fr[1] + fr[2]), stratify=y[rest], random_state=seed)
    return tr, va, te


def block_split(y, order=None, n_blocks=20, gap=5, seed=42, fr=(0.70, 0.15, 0.15)):
    """Per class, cut the (capture-ordered) rows into contiguous blocks and assign whole blocks to a split.
    `gap` rows at each block edge are dropped. Meaningful only if rows are in capture order (see audit)."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(y)) if order is None else order
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = idx[np.argsort(order[idx], kind="stable")]
        blocks = np.array_split(idx, n_blocks)
        perm = rng.permutation(n_blocks)
        n_te, n_va = max(1, round(fr[2] * n_blocks)), max(1, round(fr[1] * n_blocks))
        for k, b in enumerate(perm):
            blk = blocks[b][gap: len(blocks[b]) - gap] if len(blocks[b]) > 2 * gap + 1 else blocks[b]
            (te if k < n_te else va if k < n_te + n_va else tr).append(blk)
    return tuple(np.concatenate(s) for s in (tr, va, te))


def group_split(groups, y, seed=42, n_test_groups=None, n_val_groups=None):
    """Hold out whole signers/sessions. Returns (train, val, test) index arrays."""
    rng = np.random.default_rng(seed)
    g = np.unique(groups)
    rng.shuffle(g)
    nt = n_test_groups or max(1, round(0.15 * len(g)))
    nv = n_val_groups or max(1, round(0.15 * len(g)))
    te_g, va_g = set(g[:nt]), set(g[nt:nt + nv])
    gi = np.asarray(groups)
    te = np.where(np.isin(gi, list(te_g)))[0]
    va = np.where(np.isin(gi, list(va_g)))[0]
    tr = np.where(~np.isin(gi, list(te_g | va_g)))[0]
    return tr, va, te


def leave_one_group_out(groups):
    for g in np.unique(groups):
        te = np.where(groups == g)[0]
        yield g, np.where(groups != g)[0], te


# ------------------------------------------------------------------ synthetic data (smoke tests only)
_BONES = {"thumb": (0.35, 0.28, 0.24), "index": (0.45, 0.28, 0.22), "middle": (0.50, 0.30, 0.23),
          "ring": (0.45, 0.28, 0.22), "pinky": (0.35, 0.20, 0.18)}
_MCP = {"thumb": (-0.28, -0.30), "index": (-0.30, -0.95), "middle": (0.0, -1.0),
        "ring": (0.28, -0.95), "pinky": (0.52, -0.85)}
_SPLAY = {"thumb": -0.9, "index": -0.12, "middle": 0.0, "ring": 0.12, "pinky": 0.25}
_STATES = np.array([[0, 0, 0], [0.35, 0.6, 0.3], [1.2, 1.5, 0.8]])   # extended / half / curled (rad)


def _build_hand(flex, bone_scale, aspect):
    """flex (5,3) joint flexions -> (21,3) canonical hand (palm length 1, y up = negative)."""
    P = np.zeros((21, 3))
    for k, f in enumerate(FINGERS):
        a, b, c, d = FINGER_IDX[f]
        P[a] = (*_MCP[f], 0.0)
        phi, pos = 0.0, P[a].copy()
        for j, node in enumerate((b, c, d)):
            phi += flex[k, j]
            sp = _SPLAY[f]
            direction = np.array([np.sin(sp) * np.cos(phi), -np.cos(sp) * np.cos(phi), np.sin(phi)])
            pos = pos + direction / np.linalg.norm(direction) * _BONES[f][j] * bone_scale[k]
            P[node] = pos
    P[:, 0] *= aspect
    return P


def make_synthetic(n_per_class=120, n_signers=6, clip_len=24, seed=0):
    """Procedural 26-class two-hand-capable dataset with signer-level shifts and clip-correlated frames.

    Rows are ordered signer -> class -> clip -> frame, like a real recording dump. Returns the same dict
    layout as load_csv plus `hands`/`present`.
    """
    rng = np.random.default_rng(seed)
    prof = [rng.integers(0, 3, 5)]                                                    # confusable classes: random walk,
    while len(prof) < 26:                                                             # each new class differs from a
        cand = prof[rng.integers(len(prof))].copy()                                   # previous one in 1-2 fingers
        for k in rng.choice(5, rng.integers(1, 3), replace=False):
            cand[k] = (cand[k] + rng.integers(1, 3)) % 3
        if not any((cand == q).all() for q in prof):
            prof.append(cand)
    prof = np.array(prof)                                                             # (26,5) state ids
    two = np.zeros(26, bool); two[rng.choice(26, 15, replace=False)] = True          # ISL letters are often two-handed
    prof2 = rng.integers(0, 3, (26, 5))
    offs = rng.uniform(0.9, 1.7, 26) * rng.choice([-1, 1], 26)                        # 2nd-hand offset (palm units)
    offy = rng.uniform(-0.5, 0.5, 26)
    H, Pm, Y, S, O = [], [], [], [], []
    for s in range(n_signers):
        bone = 1 + rng.uniform(-0.12, 0.12, 5)
        aspect = 1 + rng.uniform(-0.12, 0.12)
        bias = rng.normal(0, 0.20, (5, 3))
        for c in range(26):
            n_clips = max(1, n_per_class // clip_len)
            for _ in range(n_clips):
                pose = rng.normal(0, 0.20, (5, 3))
                cam = dict(sc=rng.uniform(0.12, 0.30), cx=rng.uniform(0.3, 0.7), cy=rng.uniform(0.35, 0.7),
                           roll=rng.normal(0, 0.25), tilt=rng.normal(0, 0.12))
                for _f in range(clip_len):
                    pose = 0.93 * pose + np.sqrt(1 - 0.93 ** 2) * rng.normal(0, 0.20, (5, 3))   # AR(1) within clip
                    cam["roll"] += rng.normal(0, 0.01)
                    hands = np.zeros((2, 21, 3)); pres = np.array([True, bool(two[c])])
                    for h in range(2 if two[c] else 1):
                        st = _STATES[prof[c]] if h == 0 else _STATES[prof2[c]]
                        flex = np.clip(st + bias + pose + (0 if h == 0 else 0.05), -0.1, 1.9)
                        P = _build_hand(flex, bone, aspect)
                        if h == 1:
                            P = P * np.array([-1, 1, 1])                                    # mirrored second hand
                            P[:, 0] += offs[c]; P[:, 1] += offy[c]
                        hands[h] = P
                    cz, sz = np.cos(cam["roll"]), np.sin(cam["roll"])
                    ct, st_ = np.cos(cam["tilt"]), np.sin(cam["tilt"])
                    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ct, -st_], [0, st_, ct]])
                    hands = (hands @ R.T) * cam["sc"] + np.array([cam["cx"], cam["cy"], 0.0])
                    hands += rng.normal(0, 0.004, hands.shape)
                    if rng.random() < 0.3 and pres[1]:                                       # handedness flip
                        hands, pres = hands[::-1].copy(), pres[::-1].copy()
                    elif not pres[1] and rng.random() < 0.15:                                # single hand in slot 1
                        hands, pres = hands[::-1].copy(), pres[::-1].copy()
                    hands[~pres] = 0
                    H.append(hands); Pm.append(pres); Y.append(c); S.append(s); O.append(len(O))
    H, Pm = np.array(H), np.array(Pm)
    X = hands_to_legacy(H, Pm, "interleaved")
    return dict(X=X, y=np.array(Y), groups=np.array(S), order=np.array(O), layout="interleaved", hands=H, present=Pm)


def save_synthetic_csv(path, **kw):
    d = make_synthetic(**kw)
    df = pd.DataFrame(d["X"], columns=[f"f{i}" for i in range(LEGACY_DIM)])
    df["label"] = [LETTERS[i] for i in d["y"]]
    df["signer"] = d["groups"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
