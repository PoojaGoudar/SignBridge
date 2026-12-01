"""Continuous fingerspelling decoding.

Stage 1  StreamCommitter   : frame posteriors -> committed "slots", each KEEPING its posterior vector
                             (the original system threw this away and kept only the arg-max letter).
Stage 2  LexiconDecoder    : slots -> n-best words by lattice edit distance against a lexicon
                             (posterior-weighted substitution cost, insertion/deletion cost, word prior,
                             plus a 'raw spelling' candidate so out-of-vocabulary names are never forced).
Stage 3  (llm.py)          : optional constrained re-ranking of the n-best list with a Gemini model.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

LETTERS = [chr(65 + i) for i in range(26)]


# ----------------------------------------------------------------------------- stage 1
@dataclass
class Slot:
    t: float
    probs: np.ndarray            # mean posterior over the stable window (26,)
    @property
    def letter(self): return LETTERS[int(self.probs.argmax())]


@dataclass
class CommitterConfig:
    window: int = 5              # majority/mean smoothing window (frames)
    stable_s: float = 0.65       # a letter must be stable this long
    cooldown_s: float = 1.4      # repeating the same letter needs this gap (double letters)
    pause_s: float = 1.8         # no-hand pause -> word boundary
    min_conf: float = 0.4        # SVM/Platt probabilities are rarely >0.9 on unseen signers


class StreamCommitter:
    """Feed (t, probs|None) per frame; returns list of events: ('slot', Slot) or ('space', t)."""
    def __init__(self, cfg: CommitterConfig | None = None):
        self.cfg = cfg or CommitterConfig()
        self.buf: list[np.ndarray] = []
        self.cur = None; self.cur_t0 = 0.0; self.cur_probs: list[np.ndarray] = []
        self.last_letter = None; self.last_commit_t = -1e9
        self.no_hand_t0 = None; self.space_emitted = False; self.has_content = False; self.armed = True

    def reset(self):
        self.__init__(self.cfg)

    def step(self, t: float, probs):
        c, ev = self.cfg, []
        if probs is None:                                   # no hand in view
            self.buf.clear(); self.cur = None; self.cur_probs = []; self.armed = True
            if self.no_hand_t0 is None:
                self.no_hand_t0 = t
            if self.has_content and not self.space_emitted and t - self.no_hand_t0 >= c.pause_s:
                ev.append(("space", t)); self.space_emitted = True; self.last_letter = None
            return ev
        self.no_hand_t0 = None; self.space_emitted = False
        self.buf.append(np.asarray(probs)); self.buf = self.buf[-c.window:]
        sm = np.mean(self.buf, 0)
        k = int(sm.argmax())
        if k != self.cur:                                   # new run of the same arg-max letter
            self.cur, self.cur_t0, self.cur_probs = k, t, []
            if k != self.last_letter:
                self.armed = True                           # a different letter was seen: repeats are legal again
        self.cur_probs.append(sm)
        if t - self.cur_t0 >= c.stable_s and np.mean(self.cur_probs, 0).max() >= c.min_conf:
            if k != self.last_letter or (self.armed and t - self.last_commit_t >= c.cooldown_s):
                ev.append(("slot", Slot(t, np.mean(self.cur_probs, 0))))
                self.last_letter, self.last_commit_t, self.has_content = k, t, True
                self.armed = False                          # holding the same sign must not repeat the letter
                self.cur_t0 = t; self.cur_probs = []
        return ev


# ----------------------------------------------------------------------------- stage 2
def load_lexicon(*paths, extra=()):
    """Files with 'word' or 'word<TAB>count' per line (# comments ok). Returns {WORD: log_prior}."""
    counts = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line: continue
            parts = line.replace(",", "\t").split()
            w = "".join(ch for ch in parts[0].upper() if ch.isalpha())
            if not w: continue
            counts[w] = counts.get(w, 0) + (float(parts[1]) if len(parts) > 1 else 1.0)
    for w in extra:
        w = "".join(ch for ch in w.upper() if ch.isalpha())
        if w: counts[w] = counts.get(w, 0) + 1.0
    tot = sum(counts.values())
    return {w: float(np.log(c / tot)) for w, c in counts.items()}


@dataclass
class DecoderConfig:
    temp: float = 0.6            # posterior tempering (<1 flattens over-confident classifiers)
    ins_cost: float = 2.5        # a committed slot that belongs to no letter (spurious commit)
    del_cost: float = 3.0        # a letter of the word that was never committed (dropped letter)
    prior_weight: float = 0.35
    oov_penalty: float = 5.0     # cost of trusting the raw spelling instead of any lexicon word
    max_len_diff: int = 3
    n_best: int = 5


@dataclass
class Candidate:
    word: str
    cost: float
    in_lexicon: bool


class LexiconDecoder:
    def __init__(self, lexicon: dict, cfg: DecoderConfig | None = None):
        self.lex, self.cfg = lexicon, cfg or DecoderConfig()
        self.by_len = {}
        for w in lexicon: self.by_len.setdefault(len(w), []).append(w)

    def _logp(self, slots):
        P = np.stack([s.probs for s in slots]) ** self.cfg.temp
        P = P / P.sum(1, keepdims=True)
        return -np.log(np.clip(P, 1e-6, 1))                  # (S,26) substitution costs

    def _align(self, cost, word):
        """Lattice edit distance (S slots x |word| letters)."""
        S, W = cost.shape[0], len(word)
        ins, dele = self.cfg.ins_cost, self.cfg.del_cost
        idx = [ord(ch) - 65 for ch in word]
        D = np.zeros((S + 1, W + 1))
        D[:, 0] = np.arange(S + 1) * ins
        D[0, :] = np.arange(W + 1) * dele
        for i in range(1, S + 1):
            for j in range(1, W + 1):
                D[i, j] = min(D[i - 1, j - 1] + cost[i - 1, idx[j - 1]], D[i - 1, j] + ins, D[i, j - 1] + dele)
        return D[S, W]

    def decode(self, slots) -> list[Candidate]:
        if not slots: return []
        c = self.cfg
        cost = self._logp(slots)
        raw = "".join(s.letter for s in slots)
        raw_cost = float(cost[np.arange(len(slots)), [ord(ch) - 65 for ch in raw]].sum()) + c.oov_penalty
        cands = [Candidate(raw, raw_cost, raw in self.lex)]
        for L in range(max(1, len(slots) - c.max_len_diff), len(slots) + c.max_len_diff + 1):
            for w in self.by_len.get(L, ()):
                if w == raw: continue
                cands.append(Candidate(w, self._align(cost, w) - c.prior_weight * self.lex[w], True))
        cands.sort(key=lambda x: x.cost)
        seen, out = set(), []
        for x in cands:
            if x.word not in seen:
                seen.add(x.word); out.append(x)
            if len(out) >= c.n_best: break
        return out

    @staticmethod
    def margin(cands):
        return float("inf") if len(cands) < 2 else cands[1].cost - cands[0].cost


# ----------------------------------------------------------------------------- metrics
def levenshtein(a, b):
    D = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, D[0] = D[0], i
        for j, cb in enumerate(b, 1):
            prev, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, prev + (ca != cb))
    return int(D[len(b)])


def cer(refs, hyps):
    return sum(levenshtein(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs))
