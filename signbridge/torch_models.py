"""GPU models. Needs PyTorch >= 2.7 built with CUDA >= 12.8 for RTX 50-series (Blackwell, sm_120):

    pip install torch --index-url https://download.pytorch.org/whl/cu128

`python -m signbridge.torch_models` prints a GPU self-check. Everything also runs on CPU (slower).
NOTE: written without access to a GPU in the authoring sandbox - run `python -m signbridge.selfcheck` first.
"""
from __future__ import annotations
import time
import numpy as np
from .features import HAND_DIM, FEAT_DIM, TRAIN_AUG, augment, invariant_features


def device_report():
    import torch
    info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = torch.cuda.get_device_capability(0)
        info["arch_list"] = torch.cuda.get_arch_list()
        cap = "sm_%d%d" % info["capability"]
        info["arch_supported"] = cap in info["arch_list"] or any(a.startswith("compute_" + cap[3:]) for a in info["arch_list"])
        if not info["arch_supported"]:
            info["warning"] = (f"This PyTorch build has no kernels for {cap}. Install a CUDA 12.8+ build "
                               "(pip install torch --index-url https://download.pytorch.org/whl/cu128).")
    return info


def _build(arch, n_classes, d=96, heads=4, layers=3, drop=0.1):
    import torch, torch.nn as nn

    class LandmarkTransformer(nn.Module):
        """42 landmark tokens (+joint/hand embeddings) + 1 context token carrying the engineered features."""
        def __init__(self):
            super().__init__()
            self.tok = nn.Linear(3, d)
            self.joint = nn.Embedding(21, d)
            self.hand = nn.Embedding(2, d)
            self.ctx = nn.Sequential(nn.Linear(FEAT_DIM, d), nn.GELU(), nn.Linear(d, d))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))
            self.register_buffer("jidx", torch.arange(21).repeat(2))
            self.register_buffer("hidx", torch.arange(2).repeat_interleave(21))

        def forward(self, F):
            B = F.shape[0]
            pres = F[:, 0:2] > 0.5
            hands = []
            for s in range(2):
                c = F[:, 2 + s * HAND_DIM: 2 + s * HAND_DIM + 60].reshape(B, 20, 3)
                hands.append(torch.cat([torch.zeros(B, 1, 3, device=F.device, dtype=F.dtype), c], 1))
            x = self.tok(torch.cat(hands, 1)) + self.joint(self.jidx) + self.hand(self.hidx)
            seq = torch.cat([self.cls.expand(B, -1, -1), self.ctx(F)[:, None], x], 1)
            # CLS + context tokens are never masked, so a frame with no hand still yields a valid sequence
            pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=F.device), ~pres.repeat_interleave(21, 1)], 1)
            return self.head(self.enc(seq, src_key_padding_mask=pad)[:, 0])

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(FEAT_DIM, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, 256),
                                     nn.GELU(), nn.Dropout(drop), nn.Linear(256, n_classes))
        def forward(self, F): return self.net(F)

    return {"transformer": LandmarkTransformer, "mlp": MLP}[arch]()


class TorchClassifier:
    """sklearn-like wrapper. fit() takes raw hands so it can re-augment every epoch."""
    def __init__(self, arch="transformer", epochs=60, lr=2e-3, batch=256, wd=1e-2, smoothing=0.05,
                 device=None, seed=42, aug=TRAIN_AUG, n_classes=26, **kw):
        self.arch, self.epochs, self.lr, self.batch, self.wd = arch, epochs, lr, batch, wd
        self.smoothing, self.seed, self.aug, self.n_classes, self.kw = smoothing, seed, aug, n_classes, kw
        self.device, self.model = device, None
        self.classes_ = np.arange(n_classes)
        self.history = []

    def _dev(self):
        import torch
        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def fit(self, hands, present, y, val=None, verbose=True):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        dev = self._dev()
        self.model = _build(self.arch, self.n_classes, **self.kw).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * int(np.ceil(len(y) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.15)
        lossf = nn.CrossEntropyLoss(label_smoothing=self.smoothing)
        Fv = invariant_features(*val[:2]) if val is not None else None
        best, best_state, t0 = -1, None, time.perf_counter()
        yt = torch.as_tensor(y, dtype=torch.long)
        for ep in range(self.epochs):
            H2, P2 = augment(hands, present, rng, self.aug)
            Ft = torch.as_tensor(invariant_features(H2, P2))
            perm = torch.randperm(len(yt))
            self.model.train(); tot = 0.0
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                xb, yb = Ft[b].to(dev, non_blocking=True), yt[b].to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = lossf(self.model(xb), yb)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); tot += float(loss) * len(b)
            rec = {"epoch": ep + 1, "loss": tot / len(yt)}
            if Fv is not None:
                rec["val_acc"] = float((self.predict(Fv) == val[2]).mean())
                if rec["val_acc"] > best:
                    best = rec["val_acc"]; best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.history.append(rec)
            if verbose and (ep % 5 == 0 or ep == self.epochs - 1):
                print(f"[{self.arch}] epoch {ep + 1}/{self.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"), flush=True)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.train_s = time.perf_counter() - t0
        return self

    def predict_proba(self, F):
        import torch
        dev = self._dev(); self.model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(F), 4096):
                out.append(torch.softmax(self.model(torch.as_tensor(np.asarray(F[i:i + 4096], np.float32)).to(dev)).float(), -1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, F):
        return self.predict_proba(F).argmax(1)

    def save(self, path):
        import torch
        torch.save({"arch": self.arch, "kw": self.kw, "n_classes": self.n_classes, "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path, device=None):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        o = cls(arch=ck["arch"], n_classes=ck["n_classes"], device=device, **ck["kw"])
        o.model = _build(ck["arch"], ck["n_classes"], **ck["kw"]); o.model.load_state_dict(ck["state"]); o.model.to(o._dev())
        return o


if __name__ == "__main__":
    import json
    print(json.dumps(device_report(), indent=1, default=str))
