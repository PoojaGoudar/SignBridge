# SignBridge 2 - leakage-aware, signer-adaptive ISL fingerspelling with grounded GenAI

Upgrade of the RV University project *SignBridge*. Same task (ISL alphabet A-Z from MediaPipe landmarks), rebuilt around the question the first version could not answer: **will it work for a person it has never seen?**

| Module | What it adds over the report |
|---|---|
| `signbridge/audit.py` | Leakage audit: 1-NN random vs block vs signer split, row-order autocorrelation, verdict |
| `signbridge/features.py` | 191-d translation/scale/roll-invariant features, hand-slot canonicalisation, augmentation + 11-factor robustness suite |
| `signbridge/calibrate.py` | K-shot signer calibration (mean-shift + prototype fusion), saved as `signer_profile.npz` |
| `signbridge/decoder.py` | Posterior-preserving stream committer + lexicon lattice decoder (OOV names kept) |
| `signbridge/llm.py` | Gemini client with model fallback; **constrained** n-best re-ranking (cannot invent words) |
| `signbridge/coach.py` | Finger-state knowledge base, diagnosis, LLM coach **with rule-based faithfulness verifier** |
| `signbridge/torch_models.py` | GPU landmark-transformer / MLP, per-epoch augmentation, bf16 (RTX 5050 ready) |
| `signbridge/live.py` | Webcam app: fingerspell mode, practice mode, calibration wizard |
| `signbridge/evaluate.py` | E1 protocols, E2 robustness, E3 calibration curve, E4 word decoding |

Read `docs/EVALUATION_OF_CURRENT_STAGE.md` (critique of the submitted report) and `docs/NOVELTY_AND_EVIDENCE.md` (sources + numbers).

## Status - read this first
* **Tested here (sandbox, CPU):** features, splits, audit, committer, decoder, constrained LLM logic, verifier, session, calibration, training CLI, full evaluation - `python -m unittest discover -s tests` = 30 tests pass. Results in `results/` are from **synthetic** data and prove only that the code runs.
* **Written but NOT executed here:** PyTorch models (no torch in sandbox), the OpenCV/MediaPipe live app (no webcam), real Gemini calls (no network/key), and the real CSV path (I never saw your CSV; I only had the report).
* **Assumption to check:** CSV layout. The loader expects 127 numeric feature columns `[two-hand flag, 63 left/slot-0, 63 right/slot-1]` and a label column (`label/letter/target/class/y`). Coordinates are assumed interleaved `x,y,z` per landmark (as in the report's Eq. 3). If your columns are grouped (21 x's, 21 y's, 21 z's) pass `--layout grouped`. Wrong layout shows up immediately as poor accuracy / a failed invariance sanity check - test with `python -m signbridge.audit` first. An optional `signer`/`session`/`video` column is auto-detected and enables signer-group splits.

## Setup (Windows, RTX 5050)
```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # PyTorch >= 2.7 with CUDA >= 12.8 is required for RTX 50-series
pip install -r requirements.txt
copy .env.example .env            # put GEMINI_API_KEY in .env
# copy your MediaPipe file to models\hand_landmarker.task, your CSV to data\isl_landmarks.csv
python -m signbridge.selfcheck    # GPU arch, packages, Gemini key, 3-epoch GPU smoke test
```

## Workflow
```powershell
python -m unittest discover -s tests -v                       # logic tests, no GPU/camera needed
python -m signbridge.audit    --csv data/isl_landmarks.csv     # 1) how inflated is the random-split accuracy?
python -m signbridge.evaluate --csv data/isl_landmarks.csv     # 2) E1-E4 -> results/eval.json (add --max-train 20000 if SVM is slow)
python -m signbridge.train    --csv data/isl_landmarks.csv --arch transformer --epochs 60 --protocol block   # GPU model
python -m signbridge.train    --csv data/isl_landmarks.csv --arch svm --protocol block --final               # CPU baseline for the app
python scripts/eval_coach.py  --csv data/isl_landmarks.csv --n 200   # Gemini faithfulness rate (needs key)
python -m signbridge.live                                       # TAB mode, C calibrate, G coach, L LLM repair
```
Use `--protocol group` only if the CSV has a signer/session column. Without one, "block" is a proxy that is meaningful only if the audit says rows are in capture order.

## Personal lexicon
Add names you expect (contacts, places) to `data/personal_lexicon.txt` or `--add-word ZAINAB`. Words not in the lexicon are never forced into a wrong word.

## What to report (suggested paper/report structure)
1. Audit result (random vs block/group gap). 2. E1 table by protocol and feature set. 3. E2 robustness. 4. E3 calibration curve (measure on real held-out signers; consider recording 5-10 volunteers with consent). 5. E4 decoding, ideally on landmarks extracted from the WSLP-2025 ISL continuous-fingerspelling videos. 6. Coach faithfulness with Gemini. 7. Limitations: dataset provenance/licence, knowledge base unvalidated by native signers, fingerspelling only.

## Safety / ethics
Fingerspelling covers names and terms, not ISL. Do not present it as a replacement for interpreters; involve Deaf signers/ISLRTC material to validate the knowledge base and UX. Store no video; features are landmarks only.
