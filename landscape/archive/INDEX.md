# landscape/archive — index

Frozen provenance: do not run, do not edit. Files keep the exact
content they had when archived; git history preserves original paths.

## Archived 2026-08-02 — absorbed by the ch. 5 gate layer

The paper-keyed gates (`experiments/gates/ch5_engine/`) supersede
these; each successor gate's `GATE["supersedes"]` field records the
absorption.

| file | was | successor |
|---|---|---|
| `verify_mass_law.py` | stage 66 (mass law, complete censuses 8/16/32) | `gates/ch5_engine/gate_eng_mass.py` |
| `verify_membership_criterion.py` | stage 67 (membership criterion, 55/9,156) | `gates/ch5_engine/gate_eng_solvability.py` |
| `probe_cascade_verify.py` | cascade proof-seam audit (steps A–F) | `gates/ch5_engine/gate_eng_cascade.py` |
| `probe_parseval32.py` | the Parseval/contraction pivot test at L=32 | `gates/ch5_engine/gate_eng_collision.py` |
| `probe_lattice_box.py` | sqrt-law lattice-box decomposition (stage-66 precursor) | `gates/ch5_engine/gate_eng_mass.py` |
| `probe_mass_anomalies.py` | mass-anomaly dissection (stage-66 precursor) | `gates/ch5_engine/gate_eng_mass.py` |
| `probe_explore_deficit.py` | scratch exploration (wildcard imports, no gates) | — (dead; moved with its `probe_cascade_verify` dependency) |
| `probe_explore_depth.py` | scratch exploration (spectrum depth-decay glance) | — (dead; content superseded by `probe_m1_spectrum`) |

Archived scripts' relative imports are expected to break here: frozen
means do-not-run.

## Superseded in place (not yet moved — live import dependencies)

| file | superseded by | kept because |
|---|---|---|
| `probes/probe_m1_group.py` (lattice side) | `gate_eng_cascade` | `alpha_law` imported by live `probe_m1_spectrum`, `probe_n128_sample` |
| `probes/probe_membership.py` | `gate_eng_solvability` | library for live `probe_layer_laws32/64`, `probe_n128_sample`, `probe_torus` |
| `probes/probe_coset_law.py` | `gate_eng_solvability` | imported by `probe_membership` consumers |
| `probes/probe_saddle.py` | `gate_eng_saddle` | imported by live `probe_torus` |

These migrate when the probes that import them are themselves
resolved (frontier work: torus spectrum, generation-decay
pre-registration, n128 sampling).


## Archived 2026-08-02 (later the same day) — absorbed by the ch. 4 gate layer

| file | was | successor |
|---|---|---|
| `verify_sh_reduction.py` | stage 24 (SH reduction seam) | `gates/ch4_descent/gate_desc_pencils.py` (T2's v1-master layer: `gate_desc_master.py`) |
| `s18_sh_reduction.py` | suite wrapper of stage 24 | `gates/ch4_descent/gate_desc_pencils.py` |
| `s19_ft2_correlated.py` | FT-2 suite gate | `gates/ch4_descent/gate_desc_antisquare.py` |
| `s20_band_occupancy_DRAFT.py` | band-occupancy DRAFT | `gates/ch4_descent/gate_desc_occupancy.py` |
| `s21_even_core_DRAFT.py` | even-core DRAFT | `gates/ch4_descent/gate_desc_even.py` |


## Archived 2026-08-02 (evening) — absorbed by the ch. 2 gate layer

| file | was | successor |
|---|---|---|
| `s07_audit.py` | the standing scale-audit | A: `gates/ch2_primes/gate_prime_classlaw.py`; C: `gates/ch2_primes/gate_prime_l2_evidence.py`; B/D (attack thresholds, toy plateau): pins await the compilation chapter, recoverable here |
| `s17_zoo_families.py` | zoo pins | cliques: `gates/ch0_dictionary/gate_dict_cliques.py`; floors/fibers: l2-evidence E1; accident jumps: `gate_prime_criterion` |

## Pre-2026-08 contents

The earlier frozen arc (structure_probe through topcut_certify4,
2026-07-15..21) predates this index; see `experiments/README.md` and
the Phase A audit for their per-file dispositions.
