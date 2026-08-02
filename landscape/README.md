# landscape/ — the research frontier

Every script here is either **live frontier work** or **proven work
awaiting its v2 chapter**. Nothing here is load-bearing for the paper's
evidentiary layer — that is `gates/` (see `GATES.md`). When a chapter
absorbs a script, the owning gate names it in `supersedes` and the script
moves to `archive/` (on disk + history, untracked; ledger in
`archive/INDEX.md`).

Doctrine:

- `verify_*.py` — frozen, re-runnable audits of notes results (cited by
  stage number). Exit 0 = ALL PASS. Do not edit a passing stage except
  wrapper refactors; re-run after any touch.
- Shared kernels: the PRIMARY exact engine is the vanish rust crate;
  `../empirics/analysis/toolkit.py` is the numpy-only reference mirror
  and pod fallback, parity-enforced by
  `../empirics/analysis/verify_parity.py`. New scripts call vanish;
  never re-implement.
- Pod campaign scripts live in `../empirics/campaigns/`.
- `value_spectrum.py` stays top-level: imported by
  `verify_value_spectrum.py` and viz scripts.
- `census/` and `probes/` were archived wholesale 2026-08-02 (mortal
  probes by taxonomy); the cited-output keepers remain —
  `census_norms_exact.py` (+ s12/s16/s20 payloads),
  `probe_77569_clump.*`, `probe_lattice_box.json`,
  `probe_n128_sample.*` — flagged to proximity-companion issue #1
  (cited probe outputs are exactly the ad-hoc data the canonical store
  must absorb or retire).

## Disposition ledger (2026-08-02, post-gate-campaign)

### Live — inputs to the queued sessions

- `verify_band_identity.py` (44), `verify_shell_fold.py` (45) — the C′
  probe's theorems (sec:band-identity); direct inputs to the **C′
  quantifier audit**.
- `verify_sbc_surgery.py` (46), `verify_special_shell.py` (47),
  `verify_fiber_max.py` (50) — the SBC / special-shell complex; inputs
  to the **§5.6 species design session**.
- `verify_badline.py` (49), `verify_equidist_probe.py` (53) — the
  character-sum module's empirical start; **gated behind the C′ audit**
  (same hold as vanish #2's character-sum half).

### Pending the results chapter

The derived-spectrum / tier-law / record-anatomy program at (16,7,9) and
(32,15,17); promoted to gates when the results/compilation chapter lands,
alongside `gates/pending/` (s01, s08–s14, s15, s16).

- `verify_theorem_b_mult.py` (run by pending gate s15)
- `verify_tier_law_s16.py` (42), `verify_five_spectra.py` (43),
  `verify_spectrum_assembly.py` (40), `verify_mass_closure.py` (41)
- `verify_even_channel.py` (37), `verify_odd_channel.py` (30),
  `verify_d1_stratum.py` (39), `verify_d2_stratum.py` (38)
- `value_spectrum.py`, `verify_value_spectrum.py` (54)
- `verify_spiked_topword.py` (31), `verify_fold_bridge.py` (34)
- `verify_dilation_identity.py` — the top-cut arc (the
  dilation-averaging identity, affine bound 6435, binomial
  classification incl. the top word's 810 as an antipodal class pair);
  lands with pending gate s16. Reviewed 2026-08-02: NOT absorbed by
  `gate_prime_classlaw` B3, which uses only the histogram-invariance
  corollary.
- `verify_basecase_s8.py` (33) — thm:base-case at (8,3,5), L <= 2 with
  closed-form witnesses. Reviewed 2026-08-02: not pinned by any ch4
  gate; its v2 home is the recursion base of the interface descent —
  **flagged as an input to the §5.6 species design session** (the
  base-scale exhaustive machinery, vanish #4).

### The Hypothesis-J arc (pending results chapter, weaker claim)

Proven-but-hollow per the program ledger; results-chapter material at
best, archive candidate if that chapter doesn't want it. Keeps the
`hypj-rungs` dataset (incl. the pod-computed N(128)).

- `verify_hypj_base.py` (59), `verify_hypj_rung2.py` (60),
  `verify_hypj_rung3.py` (62), `verify_hypj_rung4.py` (64),
  `verify_sqrtlaw_decomp.py` (63)
- `verify_f7_layer.py` (61) — the F=7 danger-stratum census of the
  sign-flip at (32,16); induction-draft layer accounting between
  stages 60 and 62. Reviewed 2026-08-02: NOT absorbed by the ch4 FT-2
  gates (they cover the tiling theorem, not this layer).

### Off the mainline — the torsion toolkit

Matches the ch5 red tail (shell law / enslavement demoted from the
mainline interface). Kept, clearly marked; repurposable later.

- `verify_silence_lemma.py` (58), `verify_foldunit_derivation.py` (56),
  `verify_fiber_of_4.py` (55), `verify_bmap_derivation.py` (57),
  `verify_coherence_square.py` (65)

### Archived (gate-superseded; see `archive/INDEX.md`)

Stages 24, 29, 32, 35, 36, 48, 51, 52, 66, 67 — successors named in the
owning gates' `supersedes` fields and in GATES.md.
