# Why this is worth doing: gaps, demand, and the numbers behind them

All figures below come from sources found while preparing this version (checked Dec 2026). Where sources disagree, the range is shown. **Verify before citing in a paper** - several are news/NGO pages, not primary statistics.

## 1. Real-world need (demand)
| Claim | Number | Source |
|---|---|---|
| Certified ISL interpreters in India | "less than 300" (ISLRTC's own About page); other reports say ~250 (2017-18), 310 (Devex), "<500" (blog) | islrtc.nic.in/about-islrtc; Devex; WGBH/NPR 2018 |
| Deaf population | ~50 lakh (5 million), 2011 Census, per ISLRTC; National Association of the Deaf estimates 18 million; press cites 1.8-7 million because the census does not isolate deafness | islrtc.nic.in; NPR 2018; The World 2017 |
| => interpreters per deaf person | ~1 per 16,700 (5 M / 300) up to ~1 per 60,000 (18 M / 300). Back-of-envelope from the figures above, not an official ratio | derived |
| Interpreter training capacity | ISLRTC enrolled 45 candidates in its 2018-19 interpreter diploma; 386 government-run deaf schools listed | taxguru summary of ISLRTC updates; Devex |
| ISL dictionary size | 10,000 terms (3rd edition, Feb 2021) - most vocabulary is not fingerspelled, but names/places/technical terms are | ISLRTC updates |

Take-away: fingerspelling tutoring and transcription tools address a real shortage, but only for the *fingerspelled* part of ISL (proper nouns, terms) - state this scope openly.

## 2. Research gap A - evaluation validity (strongest argument)
Frame-level random splits over-estimate sign recognition. Recent measurements:
- Bangla SL (RSBdSL38): 96.37% stratified vs 85.18% signer-independent = -11.19 pts (arXiv 2608.06252).
- Saudi SL: 99.02% signer-dependent vs 77.71% signer-independent (arXiv 2509.03467).
- PHOENIX14T translation: GFSLT-VLP BLEU-4 falls from 21.44 to 3.59 under signer-independent evaluation (EMNLP Findings 2025, Artiaga et al.).
- Sign-language *detection*: relative accuracy drop of 4.17% (DGS) and 6.27% (Signing in the Wild) once signer overlap is removed (arXiv 2303.10782).
- A 2026 NeurIPS-track paper on South African SL alphabets argues for audited, leakage-aware splits for exactly this kind of static-alphabet task.
Almost all ISL alphabet papers in the survey report random-split accuracy. A leakage-audited ISL fingerspelling baseline with explicit block/signer protocols and a *reusable audit tool* is therefore a genuine, citable contribution (`signbridge.audit`).

## 3. Research gap B - ISL fingerspelling is two-handed and continuous
- ISL's manual alphabet is two-handed (WSLP 2025 dataset paper); BSL work (Chan et al., 2026) shows bimanual spelling brings inter-hand occlusion and co-articulation, with a best CER of 0.266 on a large annotated set.
- First continuous ISL fingerspelling dataset (Kirandevraj R et al., WSLP 2025, from ISH News): ByT5-small baseline reaches 82.91% CER. The task is wide open; static-image accuracy of 99% says almost nothing about it.
- This project contributes a *landmark-level* pipeline with a posterior-preserving committer + lexicon decoder (useful because fingerspelling is mostly names/terms) and a path to evaluate on that dataset (future work: extract landmarks from its videos; not done here).

## 4. Research gap C - signer adaptation
Shi et al. (2016, "Lexicon-free fingerspelling recognition from video: data, models, and signer adaptation") identify signer variation as a core difficulty and study adaptation. A K-shot, on-device calibration (`signbridge.calibrate`) for landmark models is cheap, measurable (accuracy vs shots) and practical. In the synthetic smoke test mean-shift alone captured most of the gain - expect to re-measure on real signers before claiming more.

## 5. GenAI component - where it is genuinely useful (and safe)
1. **Constrained re-ranking** of the decoder's n-best words with sentence context. The LLM can only return an index; invented words are rejected (unit-tested). It is skipped when the decoder is confident, so latency is only paid on ambiguous words.
2. **Grounded coach + verifier.** The LLM writes tips from measured finger-state discrepancies; a rule-based verifier checks finger names, direction, "another sign language" mentions, numbers, and blanket claims; failures are retried once, then replaced by a template. `scripts/eval_coach.py` reports first-pass faithfulness, faithful-after-repair, and fallback rate with a real Gemini key - turning the original "no hallucination" claim into a number you can defend. (Only a deliberately sloppy mock has been run in the authoring sandbox.)
3. Model names are configurable because Gemini 2.5 models are now legacy (Google deprecation page).

## 6. What is NOT claimed
No real-data result is included. Everything in `results/` was produced on **synthetic** data to prove the code runs. The numbers you must now produce on your real CSV: audit, E1-E4, coach faithfulness with Gemini.
