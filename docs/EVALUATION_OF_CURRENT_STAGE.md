# Evaluation of the project at its current stage (the submitted report)

**Overall:** a well-organised, honest-in-tone prototype with clean engineering and a good limitations section. As *research evidence* it is weak, because the headline numbers cannot show what a user will experience. As a *course project* it is solid; as something to publish or deploy it is not yet.

## What is good
- Clear pipeline (webcam -> MediaPipe -> classifier -> smoothing -> practice / transcript), reproducible split (seed 42), four models on identical data, training time reported alongside accuracy.
- The report already states its own limits (random split, synthetic benchmark, A-D reference images only). The 25-paper survey is well tabulated.
- Arithmetic checks out: 3/8/9/13 errors on 7,629 test rows match the stated accuracies; 1343.87 s / 14.49 s = 92.7x; the cGAN percentages recompute correctly.

## Problems, most serious first
1. **99.83-99.96% is almost certainly a leakage artefact.** The split is random over *frames*; consecutive webcam frames of one signer/session are near-duplicates, so the test set sits next to the training set. Recent evidence shows how large the gap can be: a Bangla SL study measured 96.37% stratified vs 85.18% signer-independent (-11.19 pts); a Saudi SL study 99.02% signer-dependent vs 77.71% signer-independent. See `NOVELTY_AND_EVIDENCE.md`. Your spread between models (0.13 pts, i.e. 3-13 images) is far smaller than this effect, so the ranking of models is also not trustworthy.
2. **"Eliminates LLM hallucination" / "hallucination-free coaching" (Sec. 5.5-5.6, abstract of Ch. 5) is unsupported.** No experiment measures it; Table 7 is qualitative. A grounded prompt reduces, not eliminates, unfaithful output. -> This project adds a rule-based verifier and a measured faithfulness rate.
3. **The continuous benchmark proves little.** Streams are built from the same held-out static frames with two linearly interpolated transition frames; a majority-vote filter trivially removes 1-2 frame flicker, so 100% sequence accuracy / 0% CER is expected by construction (the report says so itself). Real fingerspelling CER is far higher: the first ISL continuous-fingerspelling dataset (WSLP 2025) reports 82.91% CER for a ByT5 baseline.
4. **Model-selection logic is inconsistent.** Differences of 3 vs 9 errors are within sampling noise (and frames are correlated). The 1D-CNN gap between Table 4 (99.96) and Table 5 (99.91) from only a different epoch count (25 vs 12) is as large as the whole spread between models - i.e. run-to-run variance is of the order of the effect being ranked. "Macro-F1 = accuracy, therefore errors are uniform across classes" does not follow.
5. **Raw features are not invariant.** Raw MediaPipe x/y/z depend on where the hand is in the frame and how far it is from the camera; the model must learn this nuisance. The handedness-swap + max-pooling workaround (Sec. 5.5) treats a symptom (single-hand letters live in slot 0).
6. **The 1D-CNN architecture is arbitrary here.** Adjacent entries of a 127-vector are not spatial neighbours in any consistent sense; the "local spatial correlation" explanation is speculation. A skeleton-aware model (graph/transformer over landmarks) is the principled choice.
7. **cGAN is a dead end as presented.** 85.9% recognisability and a 15.5x diversity gap mean the samples are low-quality and nearly mode-collapsed; "BN causes mode collapse" rests on one run, one seed. It never feeds the system. (Train-on-synthetic-test-on-real would be the useful question.)
8. **Stale/fragile dependencies.** `gemini-2.5-flash` is listed on Google's deprecation page as a legacy model with access limited to prior users; new projects are pointed to `gemini-3.5-flash-lite` / `gemini-3.8-flash`. Hard-coding a model name will eventually fail silently (the app falls back offline).
9. **Literature gap statement is out of date.** "No continuous ISL fingerspelling resource" is no longer true (WSLP 2025 dataset). ISL's two-handed alphabet (occlusion) is a better-documented difficulty than the report uses.
10. **Housekeeping.** Dataset provenance/licence unconfirmed (stated), knowledge base is dataset-derived and unvalidated by signers (stated), no confidence intervals, one seed.

## Suggested grade-style summary
| Dimension | Assessment |
|---|---|
| Engineering / reproducibility | Good |
| Honesty of limitations | Good |
| Validity of headline metrics | Weak (random frame split) |
| Novelty | Moderate-low (classifier comparison on a saturated task); the practice-feedback idea is the interesting part |
| Real-world readiness | Prototype; unknown signer-independent accuracy |

## What this version changes (see README)
Leakage audit + block/signer-group splits; invariant features (+robustness suite); few-shot signer calibration; lexicon decoding with *constrained* LLM re-ranking; grounded coach with a verifier; configurable Gemini models; GPU transformer; tests.
