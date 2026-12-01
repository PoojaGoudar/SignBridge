"""Few-shot signer calibration (no retraining, runs in milliseconds).

A new user holds each letter for ~1 s (K frames). We (a) estimate a class-balanced feature offset between this
signer and the source population (mean-shift), and (b) fuse the base model's probabilities with a prototype
classifier built from the user's own samples. Shi et al. (2016, "Lexicon-free fingerspelling recognition from
video: data, models, and signer adaptation") showed signer adaptation matters for fingerspelling; this is a
light-weight, on-device version of that idea for landmark features.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class SignerCalibrator:
    def __init__(self, base, mu, sd, source_class_means, n_classes=26, alpha=0.5, temp=1.0, shift=True):
        """base: object with predict_proba(F). mu/sd: feature standardisation. source_class_means: (C,D) from train."""
        self.base, self.mu, self.sd = base, mu, sd
        self.src = source_class_means
        self.C, self.alpha, self.temp, self.shift = n_classes, alpha, temp, shift
        self.protos = None
        self.offset = np.zeros_like(mu)
        self.fitted_classes = np.array([], int)

    @classmethod
    def from_training(cls, base, F_train, y_train, **kw):
        mu, sd = F_train.mean(0), F_train.std(0) + 1e-6
        C = int(y_train.max()) + 1
        src = np.stack([F_train[y_train == c].mean(0) for c in range(C)])
        return cls(base, mu, sd, src, n_classes=C, **kw)

    def fit(self, F_cal, y_cal):
        cls = np.unique(y_cal)
        means = np.stack([F_cal[y_cal == c].mean(0) for c in cls])
        self.fitted_classes = cls
        self.offset = (means - self.src[cls]).mean(0) if self.shift else np.zeros_like(self.mu)
        self.protos = np.zeros((self.C, len(self.mu)))
        self.has = np.zeros(self.C, bool)
        for c, m in zip(cls, means):
            self.protos[c] = (m - self.offset - self.mu) / self.sd
            self.has[c] = True
        return self

    def _adapt(self, F):
        return F - self.offset

    def predict_proba(self, F):
        Fa = self._adapt(F)
        p = self.base.predict_proba(Fa)
        if self.protos is None or self.alpha <= 0 or self.has.sum() < 2:
            return p
        Z = (Fa - self.mu) / self.sd
        d2 = ((Z[:, None, :] - self.protos[None]) ** 2).mean(-1)
        d2[:, ~self.has] = np.inf
        logit = -d2 / (self.temp * np.median(d2[np.isfinite(d2)]) + 1e-9)
        logit -= logit.max(1, keepdims=True)
        q = np.exp(logit); q /= q.sum(1, keepdims=True)
        return (1 - self.alpha) * p + self.alpha * q

    def predict(self, F):
        return self.predict_proba(F).argmax(1)

    # persistence -> "signer profile" file the live app can load
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, offset=self.offset, protos=self.protos, has=self.has, alpha=self.alpha, temp=self.temp)

    def load(self, path):
        z = np.load(path)
        self.offset, self.protos, self.has = z["offset"], z["protos"], z["has"]
        self.alpha, self.temp = float(z["alpha"]), float(z["temp"])
        return self


def save_source_stats(path, F_train, y_train):
    C = int(y_train.max()) + 1
    np.savez(path, mu=F_train.mean(0), sd=F_train.std(0) + 1e-6,
             class_means=np.stack([F_train[y_train == c].mean(0) for c in range(C)]))


def calibrator_from_stats(base, path, **kw):
    z = np.load(path)
    return SignerCalibrator(base, z["mu"], z["sd"], z["class_means"], n_classes=len(z["class_means"]), **kw)
