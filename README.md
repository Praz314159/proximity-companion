# experiments/ — the proximity-prize experimental programs

Local, never pushed (library code that graduates goes to `vanish`). Renamed
from `useful_families/` on 2026-07-15; older memory/notes references to
`useful_families/...` point here.

Every directory is a **program** — a sustained line of attack with its own
README stating, per script: the question, the result, the output file.
Interpretation lives in `~/…/cryptography/notes/proximity_clean/` and in
session memory; this tree holds the runnable evidence.

## Layout

| dir | program | status |
|---|---|---|
| `landscape/` | **the beyond-Johnson extremal landscape** (decode axis → Theorem B_mult → syndrome zoo → top-cut certification → fold transfer / n-scaling) | ACTIVE — frontier scripts at top level, completed arc in `landscape/archive/` |
| `suite/` | claim-indexed regression suite (s01–s17): additive program (s01–s14) + the multiplicative/top-cut gates (s15 theorem, s16 certification, s17 zoo) | maintained; `suite/PLAN.md` |
| `additive/` | additive bucket / accident mechanism, q≥2 conditional-count arc (exp28–33) + bad-set analysis | complete — results written into `notes/proximity_notes/` (closure.tex etc.) |
| `data/` | shared datasets: `badset_s32.json`, s64 bad-set binaries, survivor dumps | reference |
| `viz/` | figure generators + rendered figures (frontier, zipf, constellation; trajectory-anatomy artifact source) | as needed |
| `legacy/` | frozen exp1–exp27 (pre-suite) + the July-4 monolithic README | do not modify |

GPU drivers (`decode_gpu.py`, `concentration.py`, `construct_word.py`,
`norms_gpu.py`, runbooks) live in **`vanish/gpu/`** — they ship to pods as a
unit and are tracked in the vanish repo.

## Conventions

- **Run scripts from their program directory**; outputs (`.json`, `.log`)
  land beside the script and are referenced from the program README.
- Shared datasets are read as `../data/...`.
- Every claim-bearing number must be pinned: either a golden value in
  `suite/`, a pre-registered prediction (see `vanish/gpu/RUNBOOK_DECODE.md`),
  or a cross-engine check inside the script.
- Seam discipline: new counting formulas get brute-force verification at a
  small prime before use at scale (see `landscape/descent_verify.py` for the
  pattern).

## Version control

This tree is a LOCAL-ONLY git repo (initialized 2026-07-21 for the
consolidation; never pushed — the public remote carries `vanish` only, per
the hygiene rule). Large binaries (`data/compressed/`, `*.bin`) are
gitignored but remain on disk. Snapshot before any reorganization.

## Naming convention

Active scripts are verb-prefixed by role: `verify_` (theorem/identity
verification seams), `census_` (measurements over a space), `certify_`
(exhaustive certifications), `probe_` (decisive one-shot measurements).
Suite gates are `sNN_topic.py` (claim-indexed, ordered). `legacy/`,
`landscape/archive/`, and `additive/` keep their historical `exp` names —
the notes cite them, and frozen means frozen.
