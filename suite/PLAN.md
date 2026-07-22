# Restructure plan: from ad-hoc experiments to the notes' executable companion

Goal: `useful_families/` becomes a clear, claim-indexed verification suite built
entirely on the vanish Python bindings — every module states WHICH notes claim
it verifies, runs on `import vanish` (no local numpy DP reimplementations),
emits data JSON + a styled figure + a pass/fail line. The old expN scripts
freeze in `legacy/` as the historical record (they are cited by the notes and
memory; never edit them).

## Target layout

```
suite/
  common.py          # prime generators, class-count formulas, figure style
                     # (anything heavier graduates INTO vanish, not here)
  s01_structural.py  # ladder/rung exactness (notes: ladder.tex; abs. exp2-4,13,16)
  s02_attack.py      # threshold tables (attack_thresholds.tex; abs. exp12*)
  s03_landscape.py   # q=1 sweeps: max/occupied/moments (moments+anatomy; exp17,19,20b)
  s04_anatomy.py     # censuses, decompositions, bad sets (anatomy.tex; exp20a,21,22,24,25)
  s05_spectrum.py    # character sums / Gauss periods (flat_spectrum.tex; exp20d)
  s06_toy.py         # winning sets / soundness curves (toy findings; exp23)
  s07_audit.py       # THE standing scale-audit (exp26/27): reruns every claim,
                     # writes data/audit_report.json — the suite's CI
legacy/              # exp1..exp27 + old plot scripts, frozen
data/  figures/      # outputs (kept)
README.md            # findings ledger F1-F19 (kept, gains a suite map section)
```

## Rules (mirror vanish's contract)

1. Each sN module header: the claim, the notes section, the original expN it
   supersedes, and the expected pass criteria.
2. vanish bindings only for kernels; if a module needs a kernel that doesn't
   exist, that's a vanish issue/commit FIRST (co-design loop).
3. Every module is rerunnable end-to-end and idempotent (data/ outputs keyed by
   parameters); figures regenerate from saved JSON, not from recomputation.
4. s07_audit is the acceptance test: after any vanish upgrade, run it; all
   PASS lines must hold (currently: A 23,194/23,194 pending the 11-anomaly fix,
   B 800/800, C worst L2 ratio 1.286, D exact plateau).

## Known content corrections to carry into the rewrite

- moments.tex claim "[1.000, 1.074]" -> "≤ 1.286 across 1,622 primes" (exp26-C).
- badset2 (−2,2) counts need the Galois valuation fix before predictive use.
- The 11-anomaly mechanism (p^2-divisibility vs embedding counts) and its
  census-based fix become a documented pitfall + golden test in s04.
```
