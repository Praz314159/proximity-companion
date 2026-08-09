# Data doctrine

*Data is the program's edge: cheap exact computation probes algebraic
structure that analytic reasoning cannot reach alone. This file states
the rules that let us take that seriously. Adopted 2026-07-24.*

## The store

- `data/<dataset-name>/` is the canonical home of every dataset:
  payload files plus a `card.json`.
- `data/REGISTRY.md` has one line per dataset — the index that gets
  read first.
- Nothing scientific lives outside the store. Scratch outputs die in
  `/tmp`-equivalents; the moment a number is cited anywhere (notes,
  memory, an artifact, a conversation conclusion), its dataset moves
  into the store with a card.

## The card

Every dataset carries `card.json` with:

- `name`, `description` — what this is, in the program's vocabulary;
- `instrument` — which script/kernel produced it, with the gates it
  passed (a dataset whose instrument had no gates says so, loudly);
- `parameters` — (p, s, k, t, ranges), enough to regenerate;
- `schema` — the record layout, so loaders need no archaeology;
- `verification` — the verifier script or pinned test that consumes
  this dataset, if one exists;
- `files` — the payload inventory.

## The rules

1. **No dataset without a card; no claim without a dataset.** The
   chapter-7 discipline (every numerical claim is an assertion of a
   verifier over a stored dataset) applies to everything.
2. **Campaigns write to the store directly.** New experiment scripts
   take an output dataset name, not an ad-hoc path.
3. **The battery runs on arrival.** Every new dataset gets the
   exploration battery (`analysis/battery.py`) run over its natural
   value sets; the findings report is stored beside the card. Discovery
   must not depend on someone remembering to look.
4. **Organize by algebra before looking**: the battery's transforms
   (orbit quotient, discrete log, power-residue class, 2-adic
   valuation, pairwise-relation mining) are the canonical coordinate
   systems of this program's data. Raw coordinates are one view among
   several, and usually the least informative.
5. **Public-readiness is a standing constraint**: cards and the
   registry are written as if a stranger will read them, because
   eventually one will.

## Layout note

`analysis/` is the exploration package: `registry.py` (loaders),
`transforms.py` (dlog, orbit tools), `battery.py` (the standard
exploration pass). Verifier scripts stay with their subject areas
(`landscape/`, `suite/`); they consume the store via relative paths.

## graded-dbcensus (2026-08-09)
Realized partial cores by graded surplus a = m - k' across the cell
ladder — the empirical basis of the graded bucket-rigidity
hypothesis (vanish RigidityInterface, PR #63's conditional box
result). VERDICT: extremal-word cap a = 3 at every cell (s = 16 to
128) and every stratum (l-independence exact); zero realized cores
beyond a = 3 anywhere; sampled rates at surplus >= 2 fall with s
(7e-4 at 64, 2e-4 at 128); randoms 0-2 (Haar creep); AP-structured
cores NOT enriched. Instrument: gates/frontier/gate_graded_census.py
(cross-pinned, differential-self-tested). Card:
data/graded-dbcensus/card.json.
