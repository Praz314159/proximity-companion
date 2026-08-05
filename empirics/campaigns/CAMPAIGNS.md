# The campaign manifest

Every measurement campaign lives here through its lifecycle:

- `active/` — instruments that still run. A driver is committed here
  BEFORE its campaign runs (pre-registration discipline); it stays
  while its dataset can still grow.
- `specs/` — campaign specifications and the pod runbook. A spec with
  sealed predictions precedes its driver.
- `archive/` — completed drivers, organized by the dataset they
  produced. FROZEN: archived scripts ran against the vanish of their
  day and are not maintained; the dataset + card is the scientific
  record, and regeneration is the canon's derivation scripts' job.
  On campaign completion a driver moves from `active/` to
  `archive/<dataset>/` and its card gains a `provenance.driver`
  field pointing here.

## Manifest

| script | dataset(s) | status |
|---|---|---|
| `active/prime_taxonomy.py` (+ `.toml` config, spec `specs/PRIME-TAXONOMY.md`) | prime-taxonomy | active — THE canonical prime campaign (sweep/tables/gpu/ingest/derive; consolidates certify + badset + events + l2 transport) |
| `active/rank3_cpu.py` | rank3-falsification (arm A) | active (v2, cut-driven; the 2026-08-04 run used the pre-#48 driver, see git history) |
| `active/rank3_gpu.py` | rank3-falsification (arm B) | active |
| `active/invlaw_probe.py` | rank3-falsification (inverse-law family) | active |
| `archive/tower-certificates/certify64_pod.py` | tower-certificates | frozen (superseded by prime_taxonomy's named-primes sweep arm) |
| `archive/l2-census/census_l2_s16_upload.py` | l2-census-s16 | frozen (conj:equidist ground truth, K = 1.002) |
| `archive/l2-census/census_l2_s32_upload.py` | l2-census-s32 | frozen |
| `archive/l2-census/census_l2_s32_deep_upload.py` | l2-census-s32-deep | frozen (die-out hunt, 2^24..2^31) |
| `archive/spectrum/spectrum_sweep_upload.py` | resonance-spectrum-sweep | frozen (the 32-cell sweep; record 2674) |
| `archive/spectrum/spectrum_kernel_upload.py` | resonance-spectrum-c16a13 | frozen (per-cell one-pass kernel) |
| `archive/family/familymap_upload.py` | family-map | frozen (spiked-family step 1) |
| `archive/family/lambda_sweep_upload.py` | family-resonance-sweeps | frozen (2423 -> one-parameter family) |
| `archive/family/hybrid_sweep_upload.py` | family-resonance-sweeps | frozen (odd-channel L(c, E) surface) |
| `archive/family/retune_upload.py` | retune | frozen (equal-weight summit line) |
| `archive/family/corrcheck_upload.py` | (spiked-composition anatomy) | frozen (the 2202 pointwise-bad line) |
| `archive/zoo/zoo_campaign.py` | s17_zoo_families | frozen (series extension) |
| `archive/zoo/q_axis.py` | (q-decay tables) | frozen (decay by construction) |
| `archive/zoo/construct_word.py` | legacy-mult-words | superseded by closed-form constructors ("words from theorems, not solvers" was learned here) |
| `archive/accidents/accident_extract_upload.py` | accident-identity-cards | frozen (residue-zero law evidence) |
| `archive/superseded/concentration.py` | — | superseded (pre-pool optimizer, July) |
| `archive/s4_n128/` | s4-n128-census | frozen (one-off Rust crate, level-64 S4 census) |
