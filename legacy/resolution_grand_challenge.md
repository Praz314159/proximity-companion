# Resolution status of the grand list decoding challenge

Target: the grand list decoding challenge of Arnon–Boneh–Fenzi (eprint 2026/680, Sec 1):
for C = RS[F, L, k], L smooth, rate rho in {1/2, 1/4, 1/8, 1/16}, eps* = 2^-128, constant m,

    determine the largest delta* such that |Lambda(C^{≡m}, delta*)| <= eps* |F|,

with the box of interest k <= 2^40, |F| < 2^256. Write lambda_F := log2(eps* |F|)
(= 57.93 for the paper's sextic-KoalaBear instantiation; < 128 always in the box).

## Summary of the resolution

    delta*  =  delta_min(C) − Θ( H2(rho) / lambda_F ),

with the two constants pinned as follows.

- **Attack half (UNCONDITIONAL, proven + machine-verified, this document):**
  delta* <= delta_min − D_ladder(lambda_F, rho), where D_ladder ≈ (1 − o(1))·H2(rho)/lambda_F
  up to power-of-two quantization. Concretely (n = 2^21, sextic KoalaBear,
  lambda_F = 57.93): rate 1/2: **delta* <= 0.484375** (paper's Table 5: 0.492188);
  rate 1/4: <= 0.742188; rate 1/8: <= 0.867188; rate 1/16: <= 0.933594. In the
  worst-case regime |F| = 2^256 (lambda_F = 128): rate 1/2: delta* <= 0.496094.
  This supersedes Table 5 of the paper at every row and nearly saturates the
  structural-framework ceiling delta_min − H2(rho)/lambda_F (0.4827 at rate 1/2).
- **Proof half (CONDITIONAL):** unconditionally delta* >= Johnson radius 1 − sqrt(rho)
  (minus small constants; paper's Table 1). The gap between Johnson and the attack
  line is governed by the hyperbola conjecture (below); if it holds with constant
  c(rho), then delta* >= delta_min − c(rho)/lambda_F and the challenge is resolved up
  to the constant. The conjecture is provably out of reach of min-distance-only
  arguments (F9) and of the folding induction (F8/exp6); it contains the
  beyond-Johnson problem for plain RS. However, for the extremal word class the
  problem REDUCES to a clean combinatorial question (the bucket problem, Sec 4).

The remaining open core is the proof half; everything else is now settled or reduced.

---

## 1. Theorem A: the rung construction (supersedes Cor C.6/C.7 instantiations)

**Theorem A.** Let G <= F* be the subgroup of order s = 2^a, t >= 1, q := 2^t − 1.
Partition G into the s/2^t cosets of mu_{2^t} := {x in G : x^{2^t} = 1}. Fix
r0 in [0, 2^t), a coset c0·mu_{2^t}, and a subset R of it with |R| = r0. For
b <= s/2^t − [r0 != 0], let

    F := { R ∪ C_{j_1} ∪ ... ∪ C_{j_b} :  {j_1..j_b} ⊆ remaining cosets },
    r := r0 + b·2^t.

Then F is a (G, r, q)-useful family of size C(s/2^t − [r0!=0], b).

*Proof.* For S = R ∪ C_{j_1} ∪ ... ∪ C_{j_b}, the vanishing polynomial factors as

    V_S(Y) = V_R(Y) · Π_{i=1}^{b} (Y^{2^t} − u_{j_i}),     u_j := (c_j)^{2^t},

since each full coset C_j = c_j·mu_{2^t} is exactly the root set of Y^{2^t} − u_j.
The product over cosets is a monic polynomial in Z := Y^{2^t}: write it
Z^b − e_1(u) Z^{b−1} + .... In the expansion of V_S, every monomial arising from a
term Z^{b−i} with i >= 1 has degree <= r0 + (b−1)·2^t = r − 2^t < r − q. Hence the
coefficients of Y^{r−1}, ..., Y^{r−q} of V_S all come from the single term
V_R(Y)·Y^{2^t·b}, i.e. they equal the corresponding coefficients of V_R — fixed
across F because R is fixed. So e_1(S), ..., e_q(S) are constant on F. Distinct coset
choices give distinct root sets, hence |F| = C(#available cosets, b). ∎

Machine verification: `exp13_verify_rung.py` (p = 257, s = 64, t = 2 and 3, r0 in
{0, 3, 5}; usefulness, family size, distinct codewords, exact distances, and negative
controls all check out).

Combined with Lemma C.5 (paper), with n = m·s, (r − q − 1)m < k <= rm:

    |Lambda(RS[F, L, k], 1 − r/s)| >= C(s/2^t − [r0!=0], b)      over ANY field F
                                                                  containing G.

**Optimizing (exp12):** at the paper's Sec 6.4.1 parameters, the optimum is
s_G = n = 2^21 (m = 1), t = 15, r = k + 2^15 − 1, giving list C(63, 32) = 2^59.67
>= 2^57.93 at radius delta = 1/2 − (2^15 − 1)/2^21 = **0.484375** — versus 0.492188
achievable with q <= 1 (which reproduces Table 5 exactly). Deficit doubles from
~1/128 to ~1/64. As t grows the deficit of the rung construction approaches
1/B with B := s_G/2^t the smallest power of two such that C(B−1, ~rho·B) >= 2^lambda_F,
i.e. deficit -> H2(rho)/lambda_F up to the power-of-two rounding of B — the
construction asymptotically saturates the hyperbola.

Full tables for all four challenge rates and both field regimes:
`exp12b_attack_all_rates.py` (output reproduced in Sec 5).

## 2. Theorem B: exactness at m = 1 (the attack numbers are exact, and the
## upper-bound problem for this word class is pure combinatorics)

**Theorem B.** Let m = 1 (s = n, G = L), fix lambda_1..lambda_q in F and let

    f(x) := x^r − lambda_1 x^{r−1} + ... + (−1)^q lambda_q x^{r−q},
    (r − q − 1) < k <= r.

Then Lambda(C, 1 − r/n, f) = { f − V_S : S in B_lambda }, where
B_lambda := { S ⊆ G, |S| = r : e_i(S) = lambda_i for i in [q] } is the lambda-bucket.
In particular |Lambda(C, 1 − r/n, f)| = |B_lambda| **exactly**.

*Proof.* (⊇) is Lemma C.5. (⊆): let c in C agree with f on >= r points. g := f − c is
monic of degree exactly r (deg c < k <= r) and vanishes on >= r points of G ⊆ F*, so
it has exactly r roots, all in G: g = V_S for S := roots(g) ⊆ G, |S| = r, and hence
c = f − V_S. It remains to see which S can occur. We have

    f − V_S = sum_{i=1}^{q} (−1)^i (lambda_i − e_i(S)) x^{r−i}
              − sum_{i=q+1}^{r} (−1)^i e_i(S) x^{r−i},

and c in C means deg(f − V_S) < k, i.e. the coefficient of x^{r−i} vanishes for every
i <= r − k. Since k > r − q − 1 we have r − k <= q, so the condition is exactly
e_i(S) = lambda_i for i = 1..(r − k). For the deepest-deficit choice k = r − q this
is S in B_lambda, proving the equality; for larger k in the window the same argument
gives Lambda = the (coarser) bucket on the first r − k symmetric functions, so the
list is exactly a bucket in every case. ∎

Verified: `exp14_field_sweep.py` reports extras = 0 (true list == family) at every
prime tested, as the theorem demands.

Consequences:
1. The attack values in Sec 1 are exact list sizes, not lower bounds.
2. For the extremal (C.5-form, m=1) words, BOTH halves of the challenge reduce to:

   **The bucket problem.** Determine  M(s, r, q; F) := max_lambda |B_lambda|  for
   G = mu_s ⊆ F*, s = 2^a.

   Lower bounds: structural ladder (Theorem A / F4: exactly optimal in char 0,
   exhaustively verified s <= 32) plus arithmetic accidents (F3 ideal theory).
   Conjectured upper bound: M <= max( structural, C(s, r)/p^q · poly ) — i.e.
   "structural + pigeonhole, up to lower-order factors". This is a self-contained
   question about elementary symmetric functions of subsets of roots of unity —
   strictly more structured than the general beyond-Johnson problem. Suggested tool:
   exponential sums / equidistribution of (e_1..e_q) over r-subsets of mu_s
   (Fourier over F_p^q; the t != 0 terms are subset-product Gauss-type sums).

## 2b. Theorem C: the ladder upper bound (F4's missing induction — proof found)

**Theorem C.** Let s = 2^a, G = mu_s in characteristic 0 (equivalently F_p with
p exceeding all relevant cyclotomic-integer norms), 1 <= q < r, t := ceil(log2(q+1)).
Every (G, r, q)-useful family F satisfies

    |F| <= C( s/2^t, floor(r/2^t) )        (when floor(r/2^t) <= s/2^{t+1};
                                             otherwise cap the lower index at the
                                             nearest achievable value to s/2^{t+1}).

Together with Theorem A (which achieves C(s/2^t − [r0!=0], floor(r/2^t))), this
determines M_struct(s, r, q) within a single bit, proves the quantization "even q
buys nothing", and makes the hyperbola invariant

    Delta · log2 |F|  <=  H2(r/s) + O(log(s/2^t)/(s/2^t))

a THEOREM for the structural framework (previously: exhaustively-verified
conjecture F4/F5 at s <= 32).

*Proof.* Since {zeta^0, ..., zeta^{s/2−1}} is a Q-basis of Q(zeta_s) and every
element of mu_s is ±zeta^j with j < s/2, encode S ⊆ mu_s by (a, b) in {0,1}^{s/2} x
{0,1}^{s/2} (a_j = [zeta^j in S], b_j = [−zeta^j in S]). Then
e_1(S) = sum_j (a_j − b_j) zeta^j, and by uniqueness of basis representation the
vector eps := a − b in {−1,0,1}^{s/2} is DETERMINED by lambda_1. Hence every S in F
decomposes as S = T ⊔ P with

    T := { sgn(eps_j)·zeta^j : eps_j != 0 }   (fixed across F),
    P := union of antipodal pairs {zeta^j, −zeta^j}, j in J,
    J ⊆ Z := {j : eps_j = 0},   |J| = r' := (r − w)/2,  w := |{j : eps_j != 0}|.

Pair generating function: prod_{j in J} (1 + zeta^j x)(1 − zeta^j x)
= prod_{j in J} (1 − zeta^{2j} x^2), hence

    e_v(P) = 0 for v odd,     e_{2i}(P) = (−1)^i · e_i(J~),

where J~ := { (zeta^2)^j : j in J } ⊆ mu_{s/2} and j -> (zeta^2)^j is injective on
[0, s/2). By disjointness, e_i(S) = sum_{u+v=i} e_u(T) e_v(P). Since T is fixed,
the constraints e_i(S) = lambda_i for i = 2, ..., q are triangular in the e_i(J~):
odd i give conditions with no freedom (they hold identically on the class or force
F ∩ class = ∅), and even i = 2, 4, ..., successively determine
e_1(J~), ..., e_{floor(q/2)}(J~). Therefore { J~ : S in F } is a
(mu_{s/2}, r', floor(q/2))-useful family — a fortiori, since restricting the ground
set to a subset of mu_{s/2} only shrinks the family (any family over a sub-ground-set
is a family over the full ground set). S -> J~ is injective on the class (T fixed),
so |F| <= M_struct(s/2, r', floor(q/2)).

Iterate t times: q_0 = q, q_{i+1} = floor(q_i / 2) reaches 0 after exactly
t = ceil(log2(q+1)) steps; r_{i+1} = (r_i − w_i)/2 for some w_i >= 0, so
r_t = (r − W)/2^t for some W >= 0 with W ≡ r (mod 2^t). At the last level the
constraint set is empty (q_t = 0) and the family is a free choice of r_t-subsets of a
ground set of size <= s/2^t:

    |F| <= max_{W >= 0, W ≡ r mod 2^t} C( s/2^t, (r − W)/2^t ) = C( s/2^t, floor(r/2^t) )

(the max at W = r mod 2^t when floor(r/2^t) <= s/2^{t+1}). ∎

Remark (sharpness): the exhaustive s = 16, 32 enumerations (exp3/exp4) match the
refined value C(s/2^t − [r0!=0], floor(r/2^t)), i.e. the boundary loses exactly the
one coset consumed by the partial block; the clean bound above is within one bit and
suffices for all challenge arithmetic. Consequence for the challenge: within the
useful-family framework (over any F with the structural reduction faithful), the
attack of Theorem A is OPTIMAL — pushing delta* below the Sec 5 values requires
either arithmetic accidents (Sec 3) or non-C.5-form words.

## 3. Accidents at deployment scale (corrects F7's extrapolation)

The reduction ideal ker(Z[zeta_s] -> F_p) is a rank-s/2 lattice of determinant p, so
it contains ~ C(s/2, w)·2^w / p signed 0/±1 vectors of weight w. At s = 16 (last
session's testbed) the norm bound (s/2)^{s/2} = 2^24 < 2^128 made accidents vanish for
large |F| — but this DOES NOT extrapolate: at deployment scale the counts explode.
Machine-verified (`exp15_accidents_scale.py`):

- KoalaBear (p = 2^31 − 2^24 + 1, s = 2^21): weight-3 relation density 9.5e-4
  (predicted s/(p−1) = 9.8e-4); certified examples, e.g.
  w^489441 + w^175156 − w^738572 ≡ 0 (mod p); expected ~5.4e8 weight-3 vectors.
- BabyBear (p = 2^31 − 2^27 + 1, s = 2^24): density 8.9e-3 (predicted 8.3e-3);
  expected ~2.9e11 weight-3 vectors.

Consequence: the hyperbola conjecture's "|F| large" hypothesis is quantitatively
p >> 3^{s/2}, which NO field in the challenge box (|F| < 2^256) satisfies once
s >~ 2^9. Any resolution of the proof half must handle accidents; per the bucket
problem above, the natural conjecture is that they contribute at most the pigeonhole
term C(s,r)/p^q (the Elias/volume scale, Table 4) — consistent with all s = 16
enumeration data (max observed accident concentration over pigeonhole: 1.5x).

For base-field-defined codes (SNARK practice) the pigeonhole term dominates the
structural one and reproduces Table 4's delta* = 0.468 at rate 1/2; over the sextic
extension the structural ladder (0.4844) dominates. The two regimes cross at
log2|F| ≈ lambda_F / D_ladder ≈ 64·H2(rho).

## 4. Status of the proof half (what remains open)

- Johnson radius: delta* >= 1 − sqrt(rho) − o(1), unconditional (Table 1 of paper).
- Between Johnson and the attack line: open. Established barriers (last session,
  re-validated): min-distance/pairwise arguments give exactly Johnson at every rate
  (F9); the folding induction cannot close because damaged words make singleton-heavy
  codewords Θ(list) (exp6 Claim B) — note the exp10 strata evidence for this was
  confounded (small-field volume lists), but the exp6 mechanism is field-independent.
- The hyperbola conjecture (list <= 2^{c(rho)/Delta} for Delta below capacity,
  now with the corrected hypothesis "p >> 3^{s/2}", or with an additive pigeonhole
  term in the challenge box) remains the conjectured answer; the field sweep
  (exp14/exp14b, n = 16, k = 3, deficits 1..3, p = 17..449) shows: accident-inflated
  max buckets (108/17/5 at p = 17; 44/4/3 at p = 97) collapse EXACTLY to the
  structural ladder values (28/3/3) at every prime p >= 113, true list = bucket
  exactly at every single (p, deficit) pair (Theorem B), and hill-climb search never
  beats the bucket word by more than damaged-word slack (max +5 at p = 17,
  vanishing by p = 97). This is the conjecture's claim, verified in the regime it
  actually addresses (unlike the old exp10/exp11 testbed, which sat in the excluded
  small-field regime).
- Sharpest reduced target: the bucket problem (Sec 2). A proof that
  M(s, r, q; F_p) <= (structural + C(s,r)/p^q) · 2^{o(s)} would resolve the
  challenge for the extremal word class and, combined with a (still-missing)
  reduction from arbitrary words to C.5-form words, the full challenge.
- UPDATE 2026-07-04 (F15, exp17/exp18): the bucket problem is now SOLVED at both
  ends. Small-field regime (q·sqrt(p)·log r << s·H2, all q): every bucket equals
  pigeonhole C(s,r)/p^q up to ±C(r + q·sqrt(p), r) — the flat-spectrum theorem
  (power sums of the phase multiset are dilated Gauss periods; Weil; exponential
  majorant). First unconditional beyond-Johnson list bound of the program
  (C.5/m=1 words; covers BabyBear/KoalaBear maximal domains); accident
  concentration beyond pigeonhole impossible there. Large-field end:
  p > 2^((r+1)s/2) => buckets exactly structural. Remaining: the middle regime
  (~s^2 < p < 2^{rs}, i.e. the 128/256-bit challenge fields) — next tool:
  spectral moments over the dual lattice. See
  notes/proximity_notes/notes/flat_spectrum.tex.

## 5. Verified numbers (exp12b output)

    lambda_F = 57.93 (sextic KoalaBear, |F| = 2^185.93)
    rate  capacity   antipodal(q<=1)  ladder delta*  deficit    hyperbola ceiling
    1/2   0.500000   0.492188         0.484375       0.015625   0.482739
    1/4   0.750000   0.746094         0.742188       0.007812   0.735997
    1/8   0.875000   0.871094         0.867188       0.007812   0.865618
    1/16  0.937500   0.935547         0.933594       0.003906   0.931678

    lambda_F = 128 (worst case |F| = 2^256)
    1/2   0.500000   0.498047         0.496094       0.003906   0.492188
    1/4   0.750000   0.748047         0.746094       0.003906   0.743662
    1/8   0.875000   0.873047         0.871094       0.003906   0.870754
    1/16  0.937500   0.936523         0.935547       0.001953   0.934865

(Antipodal column = paper's Table 5 method, reproduced exactly at rate 1/2: 0.492188.)

Note on the MCA grand challenge: the corresponding CA attack (Lemma C.1) requires
|Lambda_F| large over F; since the subset sums live in the base field,
|Lambda_F| <= |B| and the bound is vacuous over a degree-6 extension. The MCA
challenge's attack side therefore needs genuinely new ideas (or base-field
instantiations), and is not addressed here beyond Table 6's Theorem 4.17 bound.

## Files

- `exp12_attack_table5_row.py` — per-row Table 5 supersession (KoalaBear setting).
- `exp12b_attack_all_rates.py` — all challenge rates, both field regimes.
- `exp13_verify_rung.py` — machine verification of Theorem A with negative controls.
- `exp14_field_sweep.py` — field-size sweep at fixed n (conjecture's true regime);
  also confirms Theorem B (extras = 0).
- `exp15_accidents_scale.py` — certified low-weight ideal relations at KoalaBear /
  BabyBear scale.
