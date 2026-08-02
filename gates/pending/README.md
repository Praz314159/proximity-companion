# gates/pending — gates awaiting their v2 chapter

Real, proven, gated results whose v2 home (the results/compilation
chapters) is not yet written. They keep their v1 claim bindings and the
`_lib.report` output convention unchanged; each is promoted into a
chapter directory (and rewritten to the hardened standard, dropping
`report`) when its prose lands. The former `suite/` dissolved into this
directory 2026-08-02; its `common.py` merged into `gates/_lib.py`.

## The ledger

- `s01_structural.py` — the quantized-ladder theorems (v1 A + C).
- `s08_badset64.py` — the s = 64 bad set (w10 shards; its Parseval
  layer is already superseded by `gate_desc_occupancy`).
- `s09_mechanism.py` — the accident mechanism (one-primitive law).
- `s10_mechanism_s32.py` — the mechanism at s = 32.
- `s11_sealed_predictions.py` — the sealed w12 predictions.
- `s12_ideal_tax.py` — the ideal tax.
- `s13_ideal_tax_s64.py` — the ideal tax at s = 64.
- `s14_lambda_rigidity.py` — lambda-rigidity.
- `s15_theorem_b_mult.py` — Theorem B_mult, the multiplicative closed
  form (runs `landscape/verify_theorem_b_mult.py`).
- `s16_topcut_certify.py` — the top-cut certification pins
  (thm:tc-cert).

The s08–s14 mechanism arc lands with the results chapter alongside the
landscape pending-results bucket (see `landscape/README.md`).
