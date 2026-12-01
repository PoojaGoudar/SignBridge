"""Grounded coaching with an automatic faithfulness VERIFIER.

Retrieval  : per-letter finger-state profile mined from the dataset (build_kb) - dataset-derived heuristics,
             NOT an authoritative ISL reference (validate with native signers / ISLRTC material).
Diagnosis  : live finger flexion angles -> list of structured discrepancies (finger, expected, observed, action).
Generation : an LLM writes <=2 friendly sentences from the discrepancy facts only.
Verification: every sentence is checked against the facts (finger named? right direction? invented finger/rule?
             ASL mention? numbers?). Failing text is retried once with the issues, then replaced by a template.
The original report claimed RAG "eliminates hallucination"; here that claim becomes a measurable rate
(coach.stats / scripts/eval_coach.py).
"""
from __future__ import annotations
import json, re
from collections import Counter
from pathlib import Path
import numpy as np
from .features import (FINGERS, canonicalize, _hand_frame, finger_flexion)

STATES = ["curled", "half-bent", "extended"]
THR = (115.0, 155.0)           # flexion angle (deg): < 115 curled, 115-155 half-bent, >= 155 extended
LETTERS = [chr(65 + i) for i in range(26)]


def classify_flexion(angle):
    return (angle >= THR[0]).astype(int) + (angle >= THR[1]).astype(int)


# ----------------------------------------------------------------------------- knowledge base
def build_kb(hands, present, y, min_conf=0.6):
    h, p = canonicalize(hands, present)
    kb = {"_meta": {"source": "dataset-derived heuristics; unvalidated by native signers",
                    "thresholds_deg": {"curled_below": THR[0], "extended_from": THR[1]}}}
    for c in range(26):
        m = y == c
        if m.sum() == 0:
            continue
        entry = {"n": int(m.sum()), "n_hands": int(round(p[m].sum(1).mean())), "slots": []}
        for s in range(entry["n_hands"]):
            idx = np.where(m & p[:, s])[0]
            if len(idx) == 0:
                continue
            Qn, _, _ = _hand_frame(h[idx, s])
            st = classify_flexion(finger_flexion(Qn))                      # (n,5)
            slot = {}
            for k, f in enumerate(FINGERS):
                frac = np.bincount(st[:, k], minlength=3) / len(idx)
                slot[f] = {"state": STATES[int(frac.argmax())], "conf": round(float(frac.max()), 3),
                           "required": bool(frac.max() >= min_conf)}
            entry["slots"].append(slot)
        kb[LETTERS[c]] = entry
    return kb


def save_kb(kb, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(kb, indent=1))


def load_kb(path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- diagnosis
_ACTION = {("extended", "half-bent"): "straighten", ("extended", "curled"): "straighten",
           ("curled", "half-bent"): "curl", ("curled", "extended"): "curl",
           ("half-bent", "extended"): "bend_slightly", ("half-bent", "curled"): "open_slightly"}
INCREASE = {"straighten", "open_slightly"}


def diagnose(target: str, hands, present, kb):
    """hands (2,21,3), present (2,) -> dict(discrepancies=[...], expected_hands, observed_hands, ok)"""
    ref = kb.get(target)
    h, p = canonicalize(hands[None], present[None])
    h, p = h[0], p[0]
    out = {"expected_hands": ref["n_hands"] if ref else None, "observed_hands": int(p.sum()), "discrepancies": []}
    if not ref:
        out["ok"] = False
        return out
    for s in range(min(ref["n_hands"], int(p.sum()))):
        if s >= len(ref["slots"]):
            break
        Qn, _, _ = _hand_frame(h[s][None])
        ang = finger_flexion(Qn)[0]
        st = classify_flexion(ang)
        for k, f in enumerate(FINGERS):
            e = ref["slots"][s][f]
            if not e["required"]:
                continue
            obs = STATES[int(st[k])]
            if obs != e["state"]:
                out["discrepancies"].append({"hand": s, "finger": f, "expected": e["state"], "observed": obs,
                                             "angle_deg": round(float(ang[k]), 0), "action": _ACTION[(e["state"], obs)]})
    out["discrepancies"].sort(key=lambda d: -abs(d["angle_deg"] - {"curled": 90, "half-bent": 135, "extended": 175}[d["expected"]]))
    out["ok"] = out["observed_hands"] == out["expected_hands"] and not out["discrepancies"]
    return out


# ----------------------------------------------------------------------------- templates (offline coach)
_PHRASE = {"straighten": "Straighten your {f} finger", "curl": "Curl your {f} finger in",
           "bend_slightly": "Bend your {f} finger a little", "open_slightly": "Open your {f} finger a little"}


def _fname(f, hand, two):
    name = "thumb" if f == "thumb" else f
    return name


def template_message(target, diag, max_tips=2):
    if diag["expected_hands"] is not None and diag["observed_hands"] < diag["expected_hands"]:
        return f"Letter {target} uses {diag['expected_hands']} hand(s) - bring both hands into view."
    if not diag["discrepancies"]:
        return f"That looks right for {target}. Hold it steady."
    tips = []
    for d in diag["discrepancies"][:max_tips]:
        t = _PHRASE[d["action"]].format(f=d["finger"])
        tips.append(t.replace(" finger finger", " finger").replace("thumb finger", "thumb"))
    return ". ".join(tips) + "."


# ----------------------------------------------------------------------------- verifier
_FINGER_RX = {"thumb": r"\bthumb\b", "index": r"\b(index|pointer|pointing)\b", "middle": r"\bmiddle\b",
              "ring": r"\bring\b", "pinky": r"\b(pinky|pinkie|little)\b"}
_INC = r"(straighten|extend|stretch|open|unfold|uncurl|release|lift|raise|relax out|loosen)"
_DEC = r"(curl|bend|fold|close|tuck|flex|bring in|tighten)"
_OK = r"(good|great|correct|well done|looks right|nice|perfect)"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def verify_message(text, diag, target=None, detected=None, max_sentences=2, max_chars=240):
    """Return (ok, issues). Purely rule-based, no LLM involved."""
    issues = []
    t = text.strip()
    if not t: return False, ["empty"]
    if len(sentences(t)) > max_sentences: issues.append(f"more than {max_sentences} sentences")
    if len(t) > max_chars: issues.append("too long")
    if re.search(r"\b(ASL|American|BSL|British)\b", t): issues.append("mentions another sign language")
    if re.search(r"\d+\s*(°|degree)|\bdegrees?\b", t, re.I): issues.append("quotes raw degrees")
    if diag["expected_hands"] == 1 and re.search(r"\b(both hands|second hand|other hand|two hands)\b", t, re.I):
        issues.append("claims two hands but letter uses one")
    by_finger = {}
    for d in diag["discrepancies"]:
        by_finger.setdefault(d["finger"], d)
    if re.search(r"\b(every|each|all)( of)?( your| the| five)? ?(five )?fingers?\b", t, re.I):
        issues.append("makes a blanket claim about all fingers")
    if by_finger and not any(re.search(rx, t.lower()) for f, rx in _FINGER_RX.items() if f in by_finger):
        issues.append("does not mention any finger that needs fixing")
    for s in sentences(t):
        low = s.lower()
        for f, rx in _FINGER_RX.items():
            if not re.search(rx, low):
                continue
            inc, dec = bool(re.search(_INC, low)), bool(re.search(_DEC, low))
            if f not in by_finger:
                if inc or dec:
                    issues.append(f"gives an instruction about the {f} finger, which is already correct")
                continue
            want_inc = by_finger[f]["action"] in INCREASE
            if (want_inc and dec and not inc) or ((not want_inc) and inc and not dec):
                issues.append(f"wrong direction for the {f} finger")
            if not (inc or dec) and not re.search(_OK, low):
                issues.append(f"mentions the {f} finger without a clear instruction")
    return (not issues), issues


# ----------------------------------------------------------------------------- coach
COACH_PROMPT = """You are a friendly Indian Sign Language (ISL) fingerspelling tutor.
The learner is practising the letter {target}. A hand-tracking system measured these differences from the reference hand shape:
{facts}
Observed hands: {obs}, expected hands: {exp}.

Write at most TWO short, encouraging sentences telling the learner how to fix them.
Rules: mention ONLY fingers listed above; direction must match 'action' (straighten/open_slightly = open the finger up,
curl/bend_slightly = fold it in); no numbers or degrees; do not mention other sign languages; do not invent rules about
palm orientation, movement or facial expression.
{retry}Answer ONLY as JSON: {{"message": "..."}}"""


class GroundedCoach:
    def __init__(self, kb, client=None):
        self.kb, self.client = kb, client
        self.stats = Counter()

    def coach(self, target, hands, present, detected=None):
        diag = diagnose(target, hands, present, self.kb)
        res = {"diag": diag, "source": "template", "issues": [], "text": template_message(target, diag)}
        if diag["ok"] or self.client is None or not getattr(self.client, "available", False) or \
                (not diag["discrepancies"]):
            self.stats["template_or_correct"] += 1
            if diag["ok"]: res["source"] = "correct"
            return res
        facts = "\n".join(f"- {d['finger']} finger: expected {d['expected']}, currently {d['observed']} (action: {d['action']})"
                          for d in diag["discrepancies"][:3])
        retry = ""
        self.stats["requests"] += 1
        for attempt in range(2):
            out = self.client.generate_json(COACH_PROMPT.format(target=target, facts=facts, obs=diag["observed_hands"],
                                                                exp=diag["expected_hands"], retry=retry), max_tokens=120)
            msg = out.get("message") if isinstance(out, dict) else None
            self.stats["llm_calls"] += 1
            if not isinstance(msg, str):
                break
            ok, issues = verify_message(msg, diag, target, detected)
            if ok:
                self.stats["first_pass_ok" if attempt == 0 else "repaired_ok"] += 1
                res.update(text=msg.strip(), source="llm" if attempt == 0 else "llm_repaired", issues=[])
                return res
            self.stats["rejected"] += 1
            res["issues"] = issues
            retry = "Your previous answer was rejected because: " + "; ".join(issues) + ". Fix this.\n"
        self.stats["fallback_template"] += 1
        return res

    @property
    def faithfulness(self):
        n = self.stats["requests"]
        return None if n == 0 else {"requests": n, "llm_calls": self.stats["llm_calls"],
                                    "first_pass_faithful": self.stats["first_pass_ok"] / n,
                                    "faithful_after_repair": (self.stats["first_pass_ok"] + self.stats["repaired_ok"]) / n,
                                    "fallback_rate": self.stats["fallback_template"] / n}
