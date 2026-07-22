# additive/ — the additive bucket / accident mechanism (COMPLETE)

The q ≥ 2 conditional-count arc (2026-07-04) plus bad-set analysis. Results
are written into `notes/proximity_notes/` (closure.tex q≥2 subsection,
anatomy, mechanism); the re-runnable claim checks live in `../suite/`
(s08–s14). Kept here for provenance; run from this directory (shared data
read as `../data/`).

| script | result |
|---|---|
| `exp28_q_axis_full.py` | q-axis sweep over the s=32 bad set → `../data/qaxis_s32.json` |
| `exp29_q2_dissection.py` | 454 @ p=5857 reconstructed exactly; q=2 mass rides q=1 kernel orbits |
| `exp30_survivor_anatomy.py` | all 139 orbit-regime survivors: conditional counts ∈ {1,2,4,6} |
| `exp31_conditional_lemma.py` | mechanism candidates tested; w=4/w=16 solved, w=8/12 open (then) |
| `exp32_mechanism_hunt.py` | antipodal-pair law found: count = C(#pairs in Z, m/2) — 130/139 exact |
| `exp33_second_order.py` | all 9 deviations = certified level-16 accidents; lemma complete |
| `analyze_badset.py` | s=64 w≤12 bad-set analysis (census law, worst inflation, sealed predictions 30/30) — takes `--prefix` to the binary dataset |

Historical caution preserved from this arc: FOUR fold-sign bugs were caught
only by cross-checking (DP vs MitM, exhaustive vs formula). Any new fold code
must pair with an exhaustive check.
