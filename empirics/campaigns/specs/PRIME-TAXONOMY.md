# The prime-taxonomy campaign

*Spec ratified 2026-08-05 (canon vertical slice, companion issue #1).
One campaign, one canonical dataset: everything the program measures
about primes, consolidated.*

## Why this campaign exists (the audit)

Prime measurements were spread over three generations of conventions:
a loose card-less `badset_s32.json` (gz sha-pinned by the ch2 gate),
`tower-certificates` (named primes only), three archived l2 censuses,
`accident-identity-cards` (realized-value events, legacy), and a
25-line pod script (`certify64_pod.py`) hardcoding two primes. No
figure could read one table; the BB@64 recipe had to re-extract a
vector the pipeline once held. This campaign replaces the producers
with one driver and the payloads with one dataset.

## The dataset: `data/prime-taxonomy/`

Four jsonl tables; every row names its `instrument`, every range its
cap.

- **primes.jsonl** — per (level, p): `certify` rows carry the tier
  verdict (certify_clean vocabulary: certified / certified_at_unit /
  certified_to_weight / dirty, with censuses); `badset` rows carry
  the zero-class inversion counts (per-weight, Galois-normalized);
  `height` rows are clean-by-height certificates — for p = 1 mod s
  above the Parseval ceiling (cmax^2 * s/2)^{s/4} no kernel vector
  exists at any weight, so the >= 128-bit deployment fields
  (Goldilocks at levels <= 32, Stark252, the KZG curve scalars)
  enter as theorems, zero computation.
- **accidents.jsonl** — the 12-field AccidentEvent rows (witness
  orbit representative in hand). Exhaustive + occupancy-certified at
  s = 16/32 (CPU); exemplar-only at s = 64 (filtered ingest).
- **l2.jsonl** — per-prime L2 census rows transported from the
  archived datasets (derive-don't-migrate; sources stay frozen).
- **ranges.jsonl** — the coverage declarations: one row per (table,
  instrument, range) actually run. The no-silent-caps table; the
  density/crossover figures read coverage from here, never assume it.

## Coverage doctrine: two complementary axes

The certify sweep is **p-range-complete**: every prime in a declared
range gets a full verdict at all weights (mitm censuses at s <= 32).
The bad-set inversion is **p-complete**: ALL primes at once —
every prime any enumerated vector can visit — capped in weight and
coefficient. Their overlap is gate G2 (clean iff absent, cap-aware).
Depth knobs live in `prime_taxonomy.toml`; the config drives, the
ranges table records.

## Stages

sweep (local/pod) -> tables (local) -> [gpu -> ingest] (pod) ->
derive (local; gates + card). Each stage replaces only its own rows,
so stages rerun independently as config knobs move.

## Gates (derive refuses to write a card past a failure)

- G1: the s = 16 die-out pin (881 — prime witness norm, cofactor 1).
- G2: clean-iff-absent across certify x badset, respecting caps.
- G3: events re-derive the bad-set counts (valuation-weighted orbit
  sizes / (s/2)) on every split-safe row.
- G4: the height law against the measurements — a swept prime above
  the [-2,2] ceiling must be fully certified, and no bad-set prime
  may exceed its cmax-1 ceiling (a violation would refute Parseval).
  Live instance: the Goldilocks tower at 32 runs the census at a
  64-bit prime and lands exactly where the ceiling says (also pinned
  in the vanish test suite).
- Instrument gates upstream: vanish PR #50 suite (occupancy
  certificate, poster-prime census, scrambled-dump rejection),
  `norms_gpu.py --validate` (golden profile + exemplar association)
  before any pod dump is trusted.

## Supersessions

- `certify64_pod.py` -> archived under `archive/tower-certificates/`;
  its measurement is the sweep stage's named-primes arm.
- `badset_s32.json` (loose) -> superseded by `primes.jsonl`
  badset rows; the compressed gz stays frozen for the sha-pinned ch2
  gate. `viz/plot_landscape.py` still reads the loose file — re-point
  when next touched.
- `accident-identity-cards` stays as the realized-value record (a
  different object: subset-sum values, all coordinates); the kernel-
  vector accident inventory lives here.

## Pod TODO (next session)

`norms_gpu.py --validate` (now includes the exemplar association
gate), the four s = 64 shard dumps (w <= 12, with exemplars), then
`prime_taxonomy.py ingest` and a re-`derive`.
