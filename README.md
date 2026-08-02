# proximity-companion — the executable companion to the notes

The verification and measurement companion of the proximity-gaps /
beyond-Johnson program (`streamlined_notes_v2`). Private repo; the
public remote carries the `vanish` library only. Everything runnable
that supports the paper lives here, organized so that **verification
maps 1:1 onto the paper's structure**.

## The three layers

| layer | role | index |
|---|---|---|
| `gates/` | **assert** — the evidentiary layer. Paper-keyed gates (`gates/chN_topic/gate_<label>.py`), one per claim cluster of the v2 notes; immortal, no output files; a green run is the cited evidence. | `GATES.md` (generated — never hand-edit) |
| `empirics/` | **measure** — the data plane. `campaigns/` write to the store, `analysis/` reads it (loaders, battery, numpy parity mirror), `viz/` renders it. Doctrine in `empirics/DATA.md`. | `data/REGISTRY.md` |
| `landscape/` | **explore** — the research frontier. Frozen re-runnable stage audits, either live inputs to the queued sessions or pending their v2 chapter. | `landscape/README.md` (the disposition ledger) |

Taxonomy: **probes ask** (mortal, archived when answered), **campaigns
measure** (persist as carded datasets), **gates assert** (immortal,
paper-keyed). GPU implies campaign — except gate *scale tiers*, below.

## Gating standard (hardened, 2026-08-01)

Every new gate carries: work counters (no vacuous passes), mutation
controls (every gate proves it can fail), dataset identity pins
(`_lib.pin_file`, sha256 + size) on every store-coupled read, structured
+ random sampling, both directions of every iff, metamorphic invariance
where the algebra provides one (dilation), justified tolerances, no
stdout greps. `gates/_lib.py` is library-primary: vanish is the
authority wherever a kernel exists; generic helpers there are
parity-pinned against vanish at import (chartered to move in, vanish
issue #30). Pre-ch2 gates are being retrofitted to this standard.

Hardware rule (two-tier): every gate has a mandatory CPU baseline
(laptop/CI-runnable). Expensive assertions may add an optional GPU scale
tier that self-validates against a baseline cell and reports
`not run (no CUDA)` otherwise.

## Data

`data/` is currently **untracked** (on disk + history) pending the
canonical-store redesign — proximity-companion **issue #1**: determine
the canonical datasets claim-first, specify schemas amenable to
visualization (fiber statistics is the flagship), then conform the
gates' pins and loaders. Design doc: `vanish/design/data_canon.md`. At
that rebuild, `data/` moves to `empirics/data/` and the publication
tiers (verify vs regenerate) are decided. Until then: the store rules
of `empirics/DATA.md` still apply to anything new.

## Pending work parked here

- `gates/pending/` — proven, gated results awaiting the v2
  results/compilation chapters (s01, s08–s14 mechanism arc, s15
  Theorem B_mult, s16 top-cut pins); ledger in its README.
- `landscape/` pending-results and absorption-check buckets — see the
  disposition ledger.

## Provenance (on disk + history, untracked)

`legacy/` (exp1–27 + the July-4 README + the additive program exp28–33),
`landscape/archive/` (absorbed stages; ledger in `archive/INDEX.md`),
`data/compressed/` originals. Frozen means frozen: the notes cite them
by name; never edit.

## Running

```
python3 gates/chN_topic/gate_<label>.py   # one gate; exit 0 = evidence green
python3 gates/gen_gates.py                # regenerate GATES.md
```

GPU drivers and pod runbooks live in `vanish/gpu/` (they ship to pods as
a unit, tracked in the vanish repo).
