# The L_q quantifier audit

*Completed 2026-08-03. Companion to `GATES.md`. Question: at every link
of the chain that prices L_q (the joint list size, formerly "C′"), which
quantifier over primes is consumed — an individual named prime, or an
average/all-p statement? The named-prime picture ("face B is a theorem")
rested on the answer being "individual, everywhere"; this audit verified
it end to end.*

## Method

A quantifier trace over the v2 chapters (ch4 master + coverage split,
ch5 engine, the §5.6 design record, the ch2 interfaces): at every link
consuming a prime-dependent quantity, record the quantity, the
quantifier as consumed, and where its status is stated. One empirical
check (tower simultaneity) ran alongside.

## The ledger

| # | link | prime-dependent quantity | quantifier as consumed | status |
|---|------|--------------------------|------------------------|--------|
| 1 | ch4 master + coverage split | interface data (D_b, D_c) per level; all residue/band terms | **individual p** — the working prime, fixed once for the tower (`desc:conditional` (ii)); the only average in ch4 is over *words* (v1-master remark) | clean; the FT-2/tiling region has zero prime dependence; trichotomy stated in-text at ch4:1048 |
| 2 | tower simultaneity | cleanliness at every level at one p | **individual p**, all levels simultaneously | clean structurally: lower levels have finite proven closures (P_max(16,8) = 4993 exhaustive; s = 8 empty bad set), so any deployment-scale p is automatically clean below the top. Empirical: 40/40 clean-at-32 primes in [2³¹, 2³³] clean at 16; s = 16 additive-coordinate accidents below 20000: 6 primes, max 577. **Only the top level needs certification** |
| 3 | ch5 engine | collision bound | **none** — saddle half is entropy (p-free); character half runs over congruence/bit groups, not 𝔽_p; objects "live in characteristic zero" (ch5:84); per-prime half delegated to the envelope interface (ch5:74–76) | clean; the engine never touches p |
| 4 | §5.6 recursion | structural-vs-accident split per level | **individual p** — ring zeros vs mod-p zeros at the working prime; accident layer at the 1/p Poisson baseline iff p clean | same door as row 1, one chapter later; probe-measured (species closure probe, random words at 1/p) |
| 5 | the three-regime picture | deployment regime vs the level threshold C(n_j, r_j)² | **individual p** vs threshold | tail/exact regime at all present cells; see finding (b) for the scale limit |
| 6 | the claim itself | the theorem's quantifier | "for every cell, at any prime certified clean for its tower" | matches deployment (the field is the designer's choice); addresses Diamond–Gruen's amended capacity conjecture (their Conj 5.1) at chosen fields; to be stated explicitly, distinguished from all-field conjectures. The joint axis (q > 1, CA/MCA) adds no new prime quantifier — those statements also live at the protocol's field |

## Verdict: FAVORABLE

No link consumes an average over primes or an all-p quantifier. The
dyadic-average envelope theorem (prime:average) is *evidence*, never
*input* — both ch4 (line 1048) and ch5 (line 2229) state the trichotomy
(proven on average / conjectural at an arbitrary individual prime /
finitely checkable at a named prime) and consume only the named-prime
form. Consequences:

- **Face B reduces to `certify_clean(p, level)`** (vanish #2, first
  half): kernel/class-law closure at the top level; finiteness
  citations below. A function to run, not a conjecture to prove.
- **The character-sum half of vanish #2 closes** as not needed for the
  mainline.
- The conditional ledger of `desc:conditional` is the actual ledger:
  tail rigidity + the punctured-marked collision bound + prose +
  compilation arithmetic + two runs.

## Findings

**(a) The binding constraint is certification reach at the top level**
(ch5's closing wording: "certified at named primes *where the closure
procedure reaches*, conjectural at a named prime *beyond it*"). The
top level cannot be certified by enumeration (C(s, s/2) too large);
certification runs through the kernel/class-law closure. Reach today:
s ≤ 32 fully certified (the 23,194-prime closure law, exact, gated);
s = 64 through the w10/w12 kernel machinery — **the pending s08–s14
mechanism arc, hereby promoted to mainline-load-bearing**: it is the
top-level certification instrument at s = 64.

**(b) A scale limit, to be stated in the paper.** The named-prime form
wants the deployment prime above the top level's exactness threshold
≈ C(s, s/2)². At s = 64: threshold ≈ 2¹²¹ — a 128-bit field clears it.
At s = 128: threshold ≈ 2²⁴⁸ — a 128-bit field sits below, in the
dense regime. All present challenge cells certify cleanly; deeper
towers need larger fields or a dense-regime analysis. A domain
boundary, not a leak.

## Naming

The target quantity is **L_q(s, k, t), the joint list size** — the
maximum clique count of the joint cut of q syndromes; q = 1 recovers
L(s, k, t) (dict:list). The working label C′ is retired (registered in
`proximity.sty`, 2026-08-03, user-ratified). Correlated agreement =
statements about L_q for q > 1; mutual correlated agreement = the
affine-span quantifier.
