"""Model bundle + camera-independent session logic (unit-testable without OpenCV/MediaPipe/webcam)."""
from __future__ import annotations
import json, threading
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from .features import invariant_features
from .decoder import (StreamCommitter, CommitterConfig, LexiconDecoder, DecoderConfig, Slot, load_lexicon)
from .llm import rerank_candidates
from .coach import GroundedCoach, load_kb

LETTERS = [chr(65 + i) for i in range(26)]


class Bundle:
    """A trained recogniser: any object with predict_proba(F) over 191 invariant features."""
    def __init__(self, model, meta=None, calibrator=None):
        self.model, self.meta, self.calibrator = model, meta or {}, calibrator

    def proba(self, hands, present):
        F = invariant_features(hands, present)
        return (self.calibrator or self.model).predict_proba(F)

    @classmethod
    def load(cls, folder):
        import joblib
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        if meta["arch"] in ("transformer", "mlp_torch"):
            from .torch_models import TorchClassifier
            model = TorchClassifier.load(folder / "model.pt")
        else:
            model = joblib.load(folder / "model.joblib")
        return cls(model, meta)


@dataclass
class Word:
    raw: str
    candidates: list
    final: str
    llm: dict = field(default_factory=dict)


class Session:
    """Fingerspelling transcript + single-letter practice, driven by (t, hands, present) frames."""
    def __init__(self, bundle: Bundle, kb=None, lexicon=None, llm=None, committer_cfg=None, decoder_cfg=None,
                 llm_margin_gate=4.0, sync_llm=False):
        self.bundle, self.llm, self.sync_llm, self.gate = bundle, llm, sync_llm, llm_margin_gate
        self.committer = StreamCommitter(committer_cfg)
        self.decoder = LexiconDecoder(lexicon or {}, decoder_cfg)
        self.coach = GroundedCoach(kb, llm) if kb else None
        self.slots: list[Slot] = []
        self.words: list[Word] = []
        self.target = "A"
        self.last = {"letter": None, "conf": 0.0}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ per frame
    def update(self, t, hands=None, present=None):
        if hands is None or not present.any():
            probs = None; self.last = {"letter": None, "conf": 0.0}
        else:
            probs = self.bundle.proba(hands[None], present[None])[0]
            self.last = {"letter": LETTERS[int(probs.argmax())], "conf": float(probs.max())}
        events = self.committer.step(t, probs)
        for kind, payload in events:
            if kind == "slot":
                self.slots.append(payload)
            elif kind == "space":
                self.finalize_word()
        return self.last

    def finalize_word(self):
        if not self.slots:
            return None
        slots, self.slots = self.slots, []
        cands = self.decoder.decode(slots)
        raw = "".join(s.letter for s in slots)
        w = Word(raw=raw, candidates=cands, final=cands[0].word if cands else raw)
        self.words.append(w)
        if self.llm is not None and len(cands) > 1:
            ctx = [x.final for x in self.words[:-1]][-4:]
            def job():
                chosen, info = rerank_candidates(cands, self.llm, ctx, margin_gate=self.gate)
                with self._lock:
                    w.final, w.llm = chosen, info
            if self.sync_llm: job()
            else: threading.Thread(target=job, daemon=True).start()
        return w

    # ------------------------------------------------------------ views
    def transcript(self, raw=False):
        with self._lock:
            done = " ".join(w.raw if raw else w.final for w in self.words)
        cur = "".join(s.letter for s in self.slots)
        return (done + " " + cur).strip() if cur else done

    def backspace(self):
        if self.slots: self.slots.pop()
        elif self.words:
            w = self.words.pop(); self.slots = []
            self.committer.reset()

    def clear(self):
        self.slots, self.words = [], []; self.committer.reset()

    def practice_feedback(self, hands, present):
        if self.coach is None:
            return {"text": "No knowledge base loaded.", "source": "none"}
        return self.coach.coach(self.target, hands, present)
