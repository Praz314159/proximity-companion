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
| `landscape/` | **the beyond-Johnson extremal landscape** (decode axis → descent lemmas → prime axis → multiplicative-bucket identification) | ACTIVE — pod session live, see `vanish/gpu/RUNBOOK_DECODE.md` |
| `suite/` | claim-indexed regression suite (s01–s14): every headline claim of the additive program, re-runnable | maintained; `suite/PLAN.md` |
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
