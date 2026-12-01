"""Landmark geometry, invariant features and augmentation.

Legacy layout (from the original report): 127 = 1 + 2 hands x 21 landmarks x 3 coords,
missing hand = -1 everywhere. We convert it to a canonical (n, 2, 21, 3) tensor, then derive
features that do NOT depend on where the hand is in the frame, how far it is from the camera,
or its in-plane roll - the main nuisance factors in webcam use.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

N_LM = 21
LEGACY_DIM = 127
FINGER_IDX = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
              "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
FINGERS = list(FINGER_IDX)
TIPS = [4, 8, 12, 16, 20]
HAND_DIM = 80          # 60 coords + 10 tip distances + 10 joint angles
CROSS_DIM = 29         # rel. wrist (3) + scale ratio (1) + 5x5 tip-to-tip distances
FEAT_DIM = 2 + 2 * HAND_DIM + CROSS_DIM   # 191
# thumb flexion is measured at the IP joint; other fingers at the PIP joint
FLEX_TRIPLE = {"thumb": (2, 3, 4), "index": (5, 6, 7), "middle": (9, 10, 11),
               "ring": (13, 14, 15), "pinky": (17, 18, 19)}


# ----------------------------------------------------------------- legacy <-> tensor
def legacy_to_hands(X, layout: str = "interleaved"):
    """(n,127) legacy vectors -> hands (n,2,21,3), present (n,2) bool."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    body = X[:, 1:]
    if layout == "interleaved":      # x0 y0 z0 x1 y1 z1 ...
        h = body.reshape(n, 2, N_LM, 3)
    elif layout == "grouped":        # x0..x20 y0..y20 z0..z20
        h = body.reshape(n, 2, 3, N_LM).transpose(0, 1, 3, 2)
    else:
        raise ValueError(layout)
    present = ~np.all(h == -1.0, axis=(2, 3))
    h = np.where(present[:, :, None, None], h, 0.0)
    return h.copy(), present


def hands_to_legacy(hands, present, layout: str = "interleaved"):
    hands = np.where(present[:, :, None, None], hands, -1.0)
    n = len(hands)
    body = hands.reshape(n, -1) if layout == "interleaved" else hands.transpose(0, 1, 3, 2).reshape(n, -1)
    t = present.all(1).astype(np.float64)[:, None]
    return np.concatenate([t, body], 1)


def canonicalize(hands, present):
    """Single hand -> slot 0; two hands ordered by wrist x. Removes reliance on MediaPipe handedness."""
    h, p = hands.copy(), present.copy()
    only1 = p[:, 1] & ~p[:, 0]
    if only1.any():
        h[only1, 0] = h[only1, 1]
        h[only1, 1] = 0
        p[only1, 0], p[only1, 1] = True, False
    swap = p.all(1) & (h[:, 0, 0, 0] > h[:, 1, 0, 0])
    if swap.any():
        h[swap] = h[swap][:, ::-1].copy()
    return h, p


# ----------------------------------------------------------------- geometry
def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _hand_frame(P):
    """Wrist-centred, scale (wrist->middle MCP) and in-plane-roll normalised hand."""
    Q = P - P[:, 0:1]
    ref = Q[:, 9]
    scale = np.maximum(np.linalg.norm(ref, axis=1), 1e-6)
    rot = -np.pi / 2 - np.arctan2(ref[:, 1], ref[:, 0])   # make wrist->middle-MCP point "up"
    c, s = np.cos(rot), np.sin(rot)
    x = Q[..., 0] * c[:, None] - Q[..., 1] * s[:, None]
    y = Q[..., 0] * s[:, None] + Q[..., 1] * c[:, None]
    return np.stack([x, y, Q[..., 2]], -1) / scale[:, None, None], scale, rot


def joint_angles(Qn):
    out = []
    for f in FINGERS:
        a, b, c, d = FINGER_IDX[f]
        out.append(_angle(Qn[:, a], Qn[:, b], Qn[:, c]))
        out.append(_angle(Qn[:, b], Qn[:, c], Qn[:, d]))
    return np.stack(out, 1)  # degrees


def finger_flexion(Qn):
    """(n,5) angle in degrees at the flexion joint of each finger (180 = straight)."""
    return np.stack([_angle(Qn[:, a], Qn[:, b], Qn[:, c]) for a, b, c in FLEX_TRIPLE.values()], 1)


def _tip_dists(Qn):
    tips = Qn[:, TIPS]
    iu = np.triu_indices(5, 1)
    d = np.linalg.norm(tips[:, :, None] - tips[:, None], axis=-1)
    return d[:, iu[0], iu[1]]


def hand_features(P):
    Qn, scale, rot = _hand_frame(P)
    f = np.concatenate([Qn[:, 1:].reshape(len(P), -1), _tip_dists(Qn), joint_angles(Qn) / 180.0], 1)
    return f, Qn, scale, rot


def invariant_features(hands, present):
    """(n,2,21,3)+(n,2) -> (n,191) float32 translation/scale/roll invariant features."""
    hands, present = canonicalize(hands, present)
    n = len(hands)
    F = np.zeros((n, FEAT_DIM), np.float32)
    F[:, 0:2] = present
    scales, rots = np.ones((n, 2)), np.zeros((n, 2))
    for s in range(2):
        idx = np.where(present[:, s])[0]
        if len(idx) == 0:
            continue
        f, _, sc, rot = hand_features(hands[idx, s])
        F[idx, 2 + s * HAND_DIM: 2 + (s + 1) * HAND_DIM] = f
        scales[idx, s], rots[idx, s] = sc, rot
    idx = np.where(present.all(1))[0]
    if len(idx):
        h0, h1 = hands[idx, 0], hands[idx, 1]
        sc0, rot0 = scales[idx, 0], rots[idx, 0]
        d = h1[:, 0] - h0[:, 0]
        c, s = np.cos(rot0), np.sin(rot0)
        rel = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c, d[:, 2]], 1) / sc0[:, None]
        ratio = (scales[idx, 1] / sc0)[:, None]
        cross = np.linalg.norm(h0[:, TIPS][:, :, None] - h1[:, TIPS][:, None], axis=-1).reshape(len(idx), 25) / sc0[:, None]
        F[idx, 2 + 2 * HAND_DIM:] = np.concatenate([rel, ratio, cross], 1)
    return F


# ----------------------------------------------------------------- augmentation / perturbation
@dataclass
class AugConfig:
    rot_z: float = 0.0        # in-plane roll, +-degrees
    tilt: float = 0.0         # out-of-plane rotation (x and y axes), +-degrees
    scale: tuple = (1.0, 1.0) # camera distance
    shift: float = 0.0        # translation, fraction of frame
    jitter: float = 0.0       # per-landmark tracking noise (normalised coords)
    anatomy: float = 0.0      # per-finger bone-length factor, +-fraction (signer proxy)
    aspect: float = 0.0       # hand width factor, +-fraction (signer proxy)
    mirror: float = 0.0       # probability of horizontal mirror (left-handed signer)
    slot_swap: float = 0.0    # probability of swapping hand slots (handedness flip)


TRAIN_AUG = AugConfig(rot_z=30, tilt=15, scale=(0.7, 1.4), shift=0.08, jitter=0.004,
                      anatomy=0.10, aspect=0.08, mirror=0.3, slot_swap=0.3)

PERTURBATIONS = {   # one nuisance factor at a time -> robustness suite
    "clean": AugConfig(),
    "roll_30deg": AugConfig(rot_z=30),
    "tilt_20deg": AugConfig(tilt=20),
    "distance_x0.6-1.6": AugConfig(scale=(0.6, 1.6)),
    "translate_15pct": AugConfig(shift=0.15),
    "tracking_noise_0.01": AugConfig(jitter=0.01),
    "finger_lengths_+-15%": AugConfig(anatomy=0.15),
    "hand_width_+-12%": AugConfig(aspect=0.12),
    "mirrored_signer": AugConfig(mirror=1.0),
    "handedness_flip": AugConfig(slot_swap=1.0),
    "combined_mild": AugConfig(rot_z=15, tilt=10, scale=(0.8, 1.25), shift=0.08, jitter=0.005,
                               anatomy=0.08, aspect=0.06, mirror=0.3, slot_swap=0.3),
}


def _rotmats(rz, rx, ry):
    n = len(rz)
    cz, sz, cx, sx, cy, sy = np.cos(rz), np.sin(rz), np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    Rz = np.tile(np.eye(3), (n, 1, 1)); Rx = Rz.copy(); Ry = Rz.copy()
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = cz, -sz, sz, cz
    Rx[:, 1, 1], Rx[:, 1, 2], Rx[:, 2, 1], Rx[:, 2, 2] = cx, -sx, sx, cx
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 2, 0], Ry[:, 2, 2] = cy, sy, -sy, cy
    return Rz @ Rx @ Ry


def augment(hands, present, rng: np.random.Generator, cfg: AugConfig):
    H, P = hands.copy(), present.copy()
    n = len(H)
    U = lambda lo, hi, shape=(n,): rng.uniform(lo, hi, size=shape)
    if cfg.anatomy > 0:   # chain-scale each finger's bones
        for f in FINGERS:
            a, b, c, d = FINGER_IDX[f]
            s = (1 + U(-cfg.anatomy, cfg.anatomy, (n, 2)))[..., None]
            vb, vc, vd = H[:, :, b] - H[:, :, a], H[:, :, c] - H[:, :, b], H[:, :, d] - H[:, :, c]
            nb = H[:, :, a] + s * vb
            nc = nb + s * vc
            H[:, :, b], H[:, :, c], H[:, :, d] = nb, nc, nc + s * vd
    if cfg.aspect > 0:
        w = H[:, :, 0:1, 0:1]
        H[..., 0:1] = w + (H[..., 0:1] - w) * (1 + U(-cfg.aspect, cfg.aspect, (n, 2, 1, 1)))
    if cfg.mirror > 0:
        mir = rng.random(n) < cfg.mirror
        H[mir, :, :, 0] = 1.0 - H[mir, :, :, 0]
    if cfg.rot_z or cfg.tilt:
        m = P[:, :, None, None]
        cen = (np.where(m, H, 0).sum((1, 2)) / np.maximum(P.sum(1), 1)[:, None] / N_LM)[:, None, None, :]
        r = np.radians
        R = _rotmats(r(U(-cfg.rot_z, cfg.rot_z)), r(U(-cfg.tilt, cfg.tilt)), r(U(-cfg.tilt, cfg.tilt)))
        H = np.einsum("nij,nhlj->nhli", R, H - cen) + cen
    if cfg.scale != (1.0, 1.0):
        cen = H[:, :, 0:1].mean(1, keepdims=True)
        H = (H - cen) * U(*cfg.scale)[:, None, None, None] + cen
    if cfg.shift > 0:
        H[..., :2] += U(-cfg.shift, cfg.shift, (n, 1, 1, 2))
    if cfg.jitter > 0:
        H += rng.normal(0, cfg.jitter, H.shape)
    if cfg.slot_swap > 0:
        sw = rng.random(n) < cfg.slot_swap
        H[sw] = H[sw][:, ::-1].copy()
        P[sw] = P[sw][:, ::-1].copy()
    H = np.where(P[:, :, None, None], H, 0.0)
    return H, P
