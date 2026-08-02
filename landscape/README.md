# landscape/ — the verifier chain and analysis instruments

Layout doctrine:
- `verify_*.py` — the numbered stage chain: each is a frozen,
  re-runnable audit of a result in the notes (cited there by stage
  number). Exit 0 = ALL PASS. Do not edit a passing stage except to
  route duplicated kernels through `analysis/toolkit.py` (wrapper
  refactors only; re-run after any touch).
- `census/` — the census instruments (`census_*.py`) with their
  legacy JSON payloads alongside (pre-doctrine outputs; new datasets
  go carded into `../data/`). Run from inside the folder (outputs
  are written by bare relative name).
- `probes/` — one-off probes and certificates (`probe_*.py`,
  `certify_sparse5.py`) with their payloads.
- `value_spectrum.py` stays top-level: it is imported by
  `verify_value_spectrum.py` and two `../viz/` scripts.
- Pod campaign scripts live in `../campaigns/` (moved 2026-07-26).
- Cross-folder imports are routed by explicit `sys.path` inserts
  (`verify_height_mult.py` → `census/census_norms_exact.py`;
  `probes/probe_77569_clump.py` likewise); both re-verified green
  after the sort (2026-07-26).
- Shared kernels: the PRIMARY exact engine is the vanish rust crate
  (`Cyclo`, `fold_unit`, `valuemap_*` — see `vanish.pyi`);
  `../analysis/toolkit.py` is the numpy-only reference mirror and
  pod fallback, parity-enforced by `../analysis/verify_parity.py`.
  New scripts call vanish; never re-implement.

## Stage index

| Stage | File | Purpose (docstring head) |
|---|---|---|
| — | `verify_dilation_identity.py` | Top-cut optimality attempt — the DILATION-AVERAGING IDENTITY and its |
| — | `verify_theorem_b_mult.py` | Multiplicative Theorem B — closed-form word, proof verification seam. |
| 24 | `verify_sh_reduction.py` | Stage 24 — the SH -> stratified-rung-cut reduction, verified end to end |
| 29 | `verify_height_mult.py` | Stage 29 — verify the height-multiplicity law (j = 1, s = 2^a). |
| 30 | `verify_odd_channel.py` | Stage 30 — the odd-channel composition identification (E4 headline). |
| 31 | `verify_spiked_topword.py` | Stage 31 — the spiked-top-word identification (2202 + 2423 unified). |
| 32 | `verify_l2_tail.py` | Stage 32 — the tail-regime section of chapter 7, verified end to end. |
| 33 | `verify_basecase_s8.py` | Stage 33 — the counting theorem's base case at (8, 3, 5). |
| 34 | `verify_fold_bridge.py` | Stage 34 — the fold recursion's channel bridge (lem:fold-bridge). |
| 35 | `verify_signflip_classification.py` | Stage 35 — thm:signflip-complete: the sign-flip tier at (16,7,9), |
| 36 | `verify_p17_accident.py` | Stage 36 — the p = 17 tier-accident identity card. |
| 37 | `verify_even_channel.py` | Stage 37 — the even-channel theory's d=3 anchored stratum |
| 38 | `verify_d2_stratum.py` | Stage 38 — the d=2 anchored stratum (prop:d2-stratum, |
| 39 | `verify_d1_stratum.py` | Stage 39 — the d=1 anchored stratum (prop:d1-stratum, |
| 40 | `verify_spectrum_assembly.py` | Stage 40 — the full-spectrum assembly of the gamma = 1 cell at |
| 41 | `verify_mass_closure.py` | Stage 41 — the mass closure of the gamma = 1 cell |
| 42 | `verify_tier_law_s16.py` | Stage 42 — the tier law at (16,7,9) (thm:tier-law-s16 / |
| 43 | `verify_five_spectra.py` | Stage 43 — the five spectra at (16,7,9), all derived and closed |
| 44 | `verify_band_identity.py` | Stage 44 — the master strata identity, the excess law, and the |
| 45 | `verify_shell_fold.py` | Stage 45 — the shell-fold reduction at s=32, instrument-verified |
| 46 | `verify_sbc_surgery.py` | Stage 46 — the folded comparison evaluated: conj:sbc refuted as |
| 47 | `verify_special_shell.py` | Stage 47 — the special-shell bound at (16,7,9), proven |
| 48 | `verify_general_cut.py` | Stage 48 — the general-word folded cut bound, measured |
| 49 | `verify_badline.py` | Stage 49 — the prime-field exceptional line (thm:badline, notes |
| 50 | `verify_fiber_max.py` | Stage 50 — the fiber-max law tested at s=32 (notes |
| 51 | `verify_cube_dichotomy.py` | Stage 51 — the cube dichotomy proven and audited |
| 52 | `verify_l2_s32_envelope.py` | Stage 52 — the L2 envelope certified at s=32 from the carded |
| 53 | `verify_equidist_probe.py` | Stage 53 — the prime-field accumulation probe: value-map |
| 54 | `verify_value_spectrum.py` | Stage 54 — the character-sum instrument, gated and pinned |
| 55 | `verify_fiber_of_4.py` | Stage 55 — the fiber of 4: derivation skeleton, audited |
| 56 | `verify_foldunit_derivation.py` | Stage 56 — the fold-unit derivation of the 1250 fiber |
| 57 | `verify_bmap_derivation.py` | Stage 57 — the (b)-map port: conj:special-shell's extremal |
| 58 | `verify_silence_lemma.py` | Stage 58 — the silence lemma, proven and audited |
| 59 | `verify_hypj_base.py` | Stage 59 — Hypothesis J derived at the base rung (16 -> 8) |
| 60 | `verify_hypj_rung2.py` | Stage 60 — the 32->16 rung of Hypothesis J derived |
| 61 | `verify_f7_layer.py` | Stage 61 — the F=7 stratum of the sign-flip at (32,16) derived: |
| 62 | `verify_hypj_rung3.py` | Stage 62 — rung 3 (64 -> 32) of Hypothesis J computed, and |
| 63 | `verify_sqrtlaw_decomp.py` | Stage 63 — the sqrt law decomposed: the unit-equation count IS |
| 64 | `verify_hypj_rung4.py` | Stage 64 — rung 4 (128 -> 64) of Hypothesis J: the fourth point |
| 65 | `verify_coherence_square.py` | Stage 65 — the coherence square measured: transport commutes with |
| 66 | `archive/verify_mass_law.py` | Stage 66 — the mass law (ARCHIVED 2026-08-02; successor `gates/ch5_engine/gate_eng_mass.py`) |
| 67 | `archive/verify_membership_criterion.py` | Stage 67 — the membership criterion (ARCHIVED 2026-08-02; successor `gates/ch5_engine/gate_eng_solvability.py`) |
