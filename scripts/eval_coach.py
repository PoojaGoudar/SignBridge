"""Measure how often the LLM coach is faithful to the measured finger geometry (replaces the report's untested
"eliminates hallucination" claim with a number).

  python scripts/eval_coach.py --csv data/isl_landmarks.csv --n 200          # needs GEMINI_API_KEY in .env
  python scripts/eval_coach.py --synthetic --offline-demo                    # exercises the verifier with a deliberately sloppy mock
"""
import sys, json, argparse; sys.path.insert(0, ".")
import numpy as np
from signbridge.data import load_csv, make_synthetic
from signbridge.features import legacy_to_hands
from signbridge.coach import build_kb, GroundedCoach
from signbridge.llm import GeminiClient, CallableClient

ap = argparse.ArgumentParser()
ap.add_argument("--csv"); ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--offline-demo", action="store_true"); ap.add_argument("--out", default="results/coach_faithfulness.json")
a = ap.parse_args()
d = make_synthetic(n_per_class=48, n_signers=4) if a.synthetic else load_csv(a.csv)
H, P = (d["hands"], d["present"]) if "hands" in d else legacy_to_hands(d["X"], d["layout"])
y = d["y"]; kb = build_kb(H, P, y)
rng = np.random.default_rng(0)
if a.offline_demo:
    import random
    def sloppy(prompt):          # hallucinates ~half the time
        return {"message": random.choice(["In ASL you should curl your pinky.", "Straighten every finger and use both hands.",
                                          "Nice! Straighten your index finger.", "Curl your thumb 40 degrees."])}
    client, tag = CallableClient(sloppy), "OFFLINE DEMO with a deliberately sloppy mock (not a Gemini measurement)"
else:
    client = GeminiClient(); tag = f"Gemini models tried in order: {client.models}"
    if not client.available: sys.exit("No GEMINI_API_KEY found (put it in .env).")
coach = GroundedCoach(kb, client)
shown = 0
for _ in range(a.n):                                   # learner shows letter X while trying to sign letter T
    i, j = rng.integers(len(y)), rng.integers(len(y))
    if y[i] == y[j]: continue
    r = coach.coach(chr(65 + int(y[j])), H[i], P[i])
    if shown < 5 and r["source"].startswith("llm"): print(r["source"], "|", r["text"]); shown += 1
res = {"setting": tag, "stats": dict(coach.stats), "faithfulness": coach.faithfulness}
print(json.dumps(res, indent=1))
import os; os.makedirs("results", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
