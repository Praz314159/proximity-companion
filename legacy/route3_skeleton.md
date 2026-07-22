# Route 3: the hyperbola upper bound — target statement and proof skeleton

## Target theorem (conjecture)

Let C = RS[F, L, k] with L a smooth (power-of-two) domain, |L| = n, rate rho, and let
Delta in (0, 1) be the radius deficit from capacity: delta = (1 - rho) - Delta.
Then there is c = c(rho) such that for |F| sufficiently large relative to n:

    |Lambda(C, delta)| <= 2^{c / Delta}.

Matching lower bound: the quantized-ladder families (F4) achieve 2^{H2(rho)/Delta}
up to lower-order terms, so if the theorem holds, the answer to the grand list
decoding challenge for these codes is pinned:  delta* = capacity - Theta(1/lambda)
at security level lambda (e.g. within ~1/128 of capacity for 2^-128 targets —
matching the paper's Table 5 numbers, which come from the same construction).

Any bound of shape 2^{o(1/Delta) * anything} fails (our lower bound); any proof
must therefore lose an exponential in 1/Delta somewhere. The folding induction
below localizes exactly where.

## The mechanism (validated by exp5)

FRI-style fold at challenge gamma: g(x) = g_e(x^2) + x g_o(x^2) maps to
g_e + gamma*g_o on the squared domain. CORRECTION (2026-07-02): rate is PRESERVED
under folding, not doubled — deg < k on size n  -->  deg < ceil(k/2) on size n/2,
new rate = (k/2)/(n/2) = k/n. The evolution of the *deficit* Delta under folding is
NOT yet cleanly derived (it depends on the paired/singleton split of each codeword's
agreement: fully-paired agreement preserves the distance fraction, singletons inflate
it). Do not assert "deficit doubles" until derived. What IS established empirically
(exp5): at fixed radius fraction the distinct-codeword count collapses along ladder
rungs as the domain halves.

Empirically (p=193, n=64, s=16, r=8, the C.6 word with its 12870-codeword list):

  distinct folded codewords still delta-close to folded f, per level:
      12870 -> 12870 -> 12870 -> 70 -> 6 -> 2        (= ladder rungs, exactly)
  raw survivors carry finite-field noise: +30 extras at the 16->8 fold, ALL of
  which fold ONTO existing pair-union codewords ("3 pairs + 2 strays" sets whose
  stray parameters satisfy x*x' - gamma(x+x') = -u^2; probability ~ n/|F| each).
  gamma sweep at the 16->8 fold: ~17/193 ~ n/|F| "bad" gammas with elevated
  survivor counts; worst is gamma = 0 (550 survivors) — the degenerate
  even-part-only fold. Consistent with correlated-agreement error shapes.

Interpretation: the ladder rungs are the fixed points of folding; each fold sheds
the non-pair-structured part of the list, and the total shed mass telescopes to
exactly the hyperbola: prod of per-level lift multiplicities
  C(16,8)/C(8,4) * C(8,4)/C(4,2) * ... = C(s, r) = 2^{s*H2(rho)} = 2^{H2(rho)/Delta}.

## Induction skeleton and the two missing lemmas

Fix f with |Lambda(C_0, delta, f)| = M. Split the list by agreement geometry:
codeword c agrees with f on A_c, |A_c| >= (1-delta)n. Write A_c = P_c u S_c:
P_c = points whose negation-partner is also in A_c ("paired"), S_c = singletons.

- Pair-heavy codewords (|P_c| >= (1-delta)n - T): survive folding for every gamma
  (paired agreement is gamma-independent). These are counted by induction:
    #pair-heavy <= (max lift multiplicity) x |Lambda(C_1, delta', fold_gamma f)|.

  LEMMA L1 (lift multiplicity — believed provable): for all but O(poly(n)) bad
  gammas, the number of delta-close preimages of any single folded codeword is at
  most the local pairing count (the C(z, b)-type factor from F2's classification;
  empirically 100/70 ~ 1.4 avg at level 16->8, max small). The exp5 extras
  quantify exactly the finite-field correction ~ n/|F| per set. Strategy: the
  preimage equation is bilinear in the stray parameters (as derived in the exp5
  debug); count its solutions directly.

- Singleton-heavy codewords (|S_c| > T): these DIE under generic folding, so the
  induction never sees them; they must be counted at this level.

  LEMMA L2 (the crux — REVISED after exp6, 2026-07-02):

  L2 as naively stated ("singleton-heavy codewords are few") is FALSE. Damaging
  the C.6 word at b points and widening the radius by b/n keeps the whole
  2^{Theta(1/Delta)} list while giving exactly C(s-2, r-2)-many codewords with
  singletons exceeding their excess (exp6 Claim B: 3003 = C(14,6) at b=2, exact).
  Correct form: EXCESS-RELATIVE accounting. c survives folding iff
  |S_c| <= e_c (excess agreement); the codewords the induction loses are those
  with |S_c| > e_c, and their count must be charged against the deficit budget:
  each singleton "wastes" radius, so heavy codewords live at effectively larger
  deficit. Target statement:
      #{c in list : |S_c| > e_c + j} <= 2^{c/(Delta + j/n)} * poly
  i.e. heaviness buys the adversary nothing in the hyperbola currency.

  NEW TOOL (norm lemma — proven, tight; exp6 Claim A): for distinct codewords
  c != c', the number of fibers {x,-x} on which they agree at >= 1 point is
  <= k-1 out of n/2 (via N_d(y) = d(x)d(-x) = d_e^2 - y*d_o^2, a nonzero poly of
  degree <= k-1; nonzero by degree parity). Tight: d with k-1 roots in distinct
  fibers. This is RS-specific leverage invisible to set-system counting: distinct
  codewords cannot even *weakly track* each other across more than a 2*rho
  fraction of fibers. It is exactly the pairwise input for Johnson-type counting
  in fiber space, and it RECURSES: each fold level has its own norm lemma on its
  own fiber space.

  Checked dead end (do not retry): single-level Johnson counting with the norm
  lemma gives M <= Nz/(z^2 - 2kN), needing z > n*sqrt(rho) — the Johnson barrier
  reappears in fiber space; infeasible near capacity. The sign/anti-correlation
  obstruction also blocks naive pairwise arguments (sign-flips of heavy
  codewords are not codewords).

  Program candidates, in current order of promise:
    (a) MULTI-SCALE NORM COUNTING: apply the norm lemma at ALL ~log(1/Delta)
        fold levels simultaneously. A heavy codeword at level i still has paired
        structure descending to deeper levels; its fiber-tracking there is
        norm-bounded. Single-level counting hits Johnson; the conjecture is that
        the conjunction over levels forces the hyperbola (the budget shape
        deficit*bits <= 1 matches a per-level geometric accounting).
    (b) RECENTERING: heavy codewords exist only relative to a "damaged" center;
        repairing f costs radius (deficit) one-for-one against heaviness (exp6
        structure). Formalize: any list around f splits into lists around few
        repaired centers at smaller deficit; transportation-style argument over
        the damage budget.
    (c) Thm 5.1 (GCXK25) at the residual level where deficit reaches Johnson
        slack (residual domain ~1/Delta); check whether its sqrt loss is
        affordable there. (d) line-decoding as induction invariant (GG25).

  NOTE the budget check: at residual domain size d ~ 1/Delta, a Johnson-style
  bound gives list <= poly(d); the accumulated lift multiplicity is
  2^{O(d * H2(rho))} = 2^{O(H2(rho)/Delta)} — the hyperbola appears exactly as the
  product of lift multiplicities, i.e. the shape of the target is FORCED by the
  induction structure. This is strong evidence the skeleton is the right one.

## Falsification pressure (cheap, ongoing)

Hill-climb / local search over words f at small parameters (n <= 64, several
primes, incl. red primes) trying to exceed 2^{H2(rho)/Delta + o(1/Delta)}:
every failure is evidence for the conjecture; any success kills it and reopens
Route 2. Red primes are known to exceed the *structural* count by ideal
accidents (F3) — the conjecture's constant c and the "|F| large" hypothesis must
absorb exactly this, which Route 1's generalization will quantify.

## Empirical calibration numbers (exp5, p=193)

  bad-gamma fraction at 16->8 fold: 17/193 (n/|F| = 16/193)
  worst gamma: 0, survivors 550 vs baseline 70
  lift multiplicity at 16->8: avg 100/70, all extras "3 pairs + 2 strays"
