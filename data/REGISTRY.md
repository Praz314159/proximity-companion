# Data registry

One line per dataset; every dataset has a `card.json` beside its payload. See `../DATA.md` for the doctrine.

- **record-words-s32** — The three record words at (32,15,17), p=2130706433: L=2423 (seed 114), L=2202 (seeds 53, 71). (3 files)
- **family-resonance-sweeps** — Hybrid sweep (64 cells, (c,E)-family refuted -> resonance) and lambda-resonance profile of the 2423 word (delta at +/-lambda*, dyadic side-lobes). (2 files)
- **family-map** — The spiked-top-word family map: weight-plane anatomy at 3 known cells + all 512 (class,pair) cells x 5 transplants + 96 dilation-covariant orbit checks (96/96 exact). (2 files)
- **retune** — Per-cell equal-weight summit scan on the record line (omega in {6,22}): summit law = f(ord(gamma)); peak L=2472 at class 16; resonant lambda in lambda*. (2 files)
- **l2-census-s16** — Exhaustive pointwise L2 census at (16,7)/r=8: every p = 1 mod 16 to 1e6 (9,761 primes, certified). (4 files)
- **l2-census-s32** — Pointwise L2 census at (32,15)/r=16 (601M subsets per prime): 196 primes dense-to-20k + log-spaced to 2^24. (3 files)
- **l2-census-s32-deep** — Deep probes 2. (4 files)
- **accident-identity-cards** — Terminal s=32 accidents dissected: residue-zero law (20/20), zero-class ranks per (p,j), exact lifts give N(v) = p x tiny cofactor (ramification dust). (2 files)
- **resonance-spectrum-c16a13** — Complete lambda(S)-vote spectrum of cell (c=16, a={13,29}): 262,376 weight points at mult >= 100, discrete bands; tiers L = 2472/2176/1902/1228 (decode-confirmed); 2176-family on 8 hyperbolas lam_a*lam_b = c. (1 files)
- **cloud-census-s32-legacy** — per-prime cloud/census summaries, ~600 primes below 1e5 (pre-VsSpace era; read-only provenance).
- **resonance-spectrum-sweep** — 32-cell spectrum census at (32,15,17): tier spectrum = f(ord(gamma)) exactly (6 types), global record L=2674 (ord 1), power-class dichotomy. (36 files)
- **certificate-shootout** — strata-quotient bounds beat interpolation (vacuous) at every stratum; slack 20-245x; exact zero-certificates at boundary strata. (1 file)
- s32-accident-probe — sign-flip tier across primes: 2674 stable at large p (2 primes), decaying accident profile at small p, no collision signal; 4sqrt2-word L=1932
- cell-spectrum-gamma1 — the derived spectrum of the rational cell at (16,7,9): anchored census, type-B lines, tier degeneracies, active-grid L-matrix, moment ledger; mass closure verified (stage 41); figures
- value-spectrum-s32 — complete character spectrum S(chi) of the shell value map at KKH-sized primes (100129, 299969); gates: Parseval + factorization identity; findings: resonance rare (outlier counts), localization fiber 1250 at v=4; figures: fold-unit lattice, census distributions, growth laws, prime-axis panorama (in l2-census-s32). Verifier: stages 54-56, 63.
- **s4-n128-census** — S4 exact G1-criterion census at level 64 (MITM, pod): predicted N(128) = 3,758,482,820 = ground truth EXACTLY; full budget/M1/M2/solvable tallies; 100,044 exact-verified sample solutions. Gate at 32: 26,084 exact. (3 files)
- **tower-certificates** — named-prime tower cleanliness certificates at wmax=12 (KB, BB; levels 64/32/16/8), the first level-64 portraits via the sort-join census: first zero-class weight 11 (KB) vs 8 (BB) — the standard 31-bit primes part ways at level 64, KB cleaner by three weights. (1 file)
- **rank3-falsification** — adversarial test of tail rigidity at the rank-3 corners, both cells: PREDICTION 1 HOLDS (no rank-3 word above the rank-2 tier; 0 tier hits); base cell S1 exhaustive best 8 vs 18; (32,15,17) best novel 1711 = peak of the NEW inverse-point-law graded family (m in {4,8}, minus sign, v2(j)-graded, 64% of tier); summit's best neighbor in-family (2472). Arm A completion pending. (6 files)
