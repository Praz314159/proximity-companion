# landscape/ — the beyond-Johnson extremal landscape program

**Question:** what are the words with the largest lists beyond the Johnson
radius on smooth-domain RS codes, and what bounds them?
**Answer so far (2026-07-14/15):** they are **multiplicative buckets** — words
whose agreement sets form a Graham–Sloane class with frozen top symmetric
function e_t(A) = ∏A ∈ μ_s — p-independent, exactly characterized at q = 1,
provably not extendable to q ≥ 2 by moment-freezing. The prize question is now
the q-decay of the family (pod experiments, `vanish/gpu/RUNBOOK_DECODE.md`).

Companion notes: `notes/proximity_clean/STRATEGY-2026-07-15.md` (superseded in
part), `DESCENT-2026-07-15.md` (current). Artifact: trajectory anatomy
(`../viz/trajectory_anatomy.html`).

## The arc, stage by stage

| stage | script | question | key result | output |
|---|---|---|---|---|
| 1 discovery | `exp_s16_discovery.py` | do unbiased searches find buckets? | 640 anneals rediscover the 70-bucket; bimodal gap | `s16_discovery.json` |
| 2 coverage | `exp_s16_rate_half.py` | can sampling characterize extremizers? | 600 runs → 600 distinct attractors; coverage ≈ 0 | `s16_rate_half.json` |
| 3 convergence | `sweep.py` | was "buckets win" an artifact? | YES — converged climbs beat buckets 10–20× beyond Johnson | `sweep_s16.json` |
| 4 phase map | `map_capacity.py` | where does bucket-extremality fail? | exactly at Johnson, both rates | `map_capacity.json` |
| 5 structure probe | `structure_probe.py` | are extremizers structured? | "structureless" — WRONG, see stage 10 (probe missed e_t) | (log) |
| 6 dynamics | `trajectories.py` | what do climbs look like? | bucket basin = binomial ladder; entropy basin = ×2 doubling; basins disjoint | `trajectories.json` |
| 7 descent lemmas | `descent_verify.py` | L1a/b/c identities (through-point bijection, carry, neighbor-sum) | ALL PASS, brute-force seamed at p=17; rung ineq M_t(n,k) ≤ (n/t)M_{t−1}(n−1,k−1) | (log) |
| 8 growth law | `l2_slices.py` | growth factor + K-ladder | growth ≈ n/(n−t); rungs tight <1%; recursion certifies under-convergence | `l2_slices.json` |
| 9 prime axis | `rung_vs_p.py` | does the max depend on p / accidents? | NO: K = 808–810 at all 12 primes incl. all 5 accident primes (mean swings 660×) | `rung_vs_p.json` |
| 10 design extraction | `design_extract.py` | is it the same object across primes? | identical hypergraph (dihedral-canonical), complement-closed, Aut = 16 | `design_extract.json` |
| 11 identification | `verify_gs.py` | generating rule? | **Graham–Sloane / frozen ∏A**; 810 = N₄(16,8); 715 = C(16,9)/16; μ₁₅/F₆₁ out-of-sample → 429 ✓ | (log) |
| 12 q-decay + rank test | (inline, session 2026-07-15) | does the family extend to q ≥ 2? | NO: all double-frozen classes have kernel = code exactly; q-decay 810 → 14 → ≲6 | memory + DESCENT note |
| 13 hybrid ladder | `hybrid_rank.py` | third mechanism at q ≥ 2? | multiplicative ladder: fold + frozen product; K(32,16,18) ≥ 715, kernel k+2^a | `hybrid_rank.log` |
| 14 **theorem** | `theorem_b_mult.py` | prove the design | **Theorem B_mult PROVEN: w = x^k − γx^{s−1}, D_T = 1 − ζ^{c−ΣT}**; = solved words at s=16/32; F₃₁ anomaly resolved; q-axis = cliques of syndrome hyperplane cuts (T1–T9 all pass) | `THEOREM-B-MULT-2026-07-21.md` |
| 15 hyperplane zoo | `hyperplane_zoo.py` + `_zoo2.py` | other families beyond additive/mult? | **YES: e₄(S̄)=0 → 266 codewords (word x¹¹, p-free, 298@97) + ratio e₆=ρe₂ → 204**; RANSAC max = distance-1 words (cut 6435, L=1 — multiplicity trap); top cut 810 unbeaten; clique identity verified live | `hyperplane_zoo*.json` |
| 16 depth census | `zoo_depth2.py` | do the new families carry depth? | **NO: e₄ and ratio have 0 genuine 9-cliques (all p)**; depth-2 order: mult fold-ladder **7** (agreement 10, p-independent incl. 97 — accident-immune) > additive C.5 **3** (→5 at 97, accident-susceptible) > zoo 0/1; supports C′ | (console) |
| 17 top-cut attempt | `topcut_attempt.py` | prove top-cut optimality | **dilation-averaging identity (exact): \|Z(b)\| = (1/s)Σ_S #μ_s-roots of P_S**; affine stratum ≤ 6435 tight (= distance-1 words); binomial {0,s/2} stratum CLOSED all p (max 810 = top word); {0,j} → classical bucket per coordinate; reduced core = ≥3-sparse root-count lemma (Lam–Leung territory) | `TOP-CUT-2026-07-21.md` |
| 18 reduced lemma | `topcut_lemma.py` | census + level descent | Reduced Lemma holds everywhere probed (max 810, runner-up 698); T2′ proven 28/28; degenerate loci classified (odd → antipodal 70, fold recursion; top-coord → ∅; NEW loci D(2,4)=34 w/ forced e₆=0, D(2,6)=70 ≠ antipodal) | (console) |
| 19 nondeg mass | `nondeg_mass.py` | last estimate | **ratio-plane reformulation: nondeg cut = mass on one line**; census 56 supports ×2 primes identical: B₂ = 64, max line mass **628 = 698 − 70** (the (2,6) axis); estimate holds w/ margin, remainder = finite enumeration + CRT certification | (console) |
| 20 **certified** | `topcut_certify.py` | exhaustive trinomial certification | transfer lemma (mod-p max ≥ char-0 max) + ALL lines/strata at 257/113/97: **global max 698 everywhere (= ratio family); THEOREM: top-cut optimality for all ≤3-sparse words, unique max 810 = top word**; 762 double-count bug caught by decode cross-check | `topcut_certify.json` |
| 21 **4-sparse** | `topcut_certify4.py` | exhaustive 4-sparse (planes) | raw cut violated (48 planes to **3074 = antipodal-pair bumps**, structural) but ALL exceeders decode to L ≤ 172 → **THEOREM: ≤4-sparse top-cut optimality as L-statement (unique max 810)**; correct invariant = codeword count, monsters = near-code riders | `topcut_certify4.json` |
| 22 **5-sparse** | (inline, vanish.cut_max_sparse 5-supports) | close the next stratum | all 56 supports exhaustive @97 in ~19min; 8 exceeders = ALL known monsters (3074→L=72, 1336→L=50); **≤5-sparse L-certification HOLDS**; 3 strata, zero new families → dense bulk is where the action is | (console) |
| 23 **n-scaling** | (inline, 471M-set CPU decodes) | the decisive C′ probes at the doubled scale | **(32,14,16)@KB: composed fold-ladder → L = 810 EXACTLY (agreement 16, zero excess, FT-2 saturated at equality); (32,14,18)@65537: composed 18-word → L = 18 EXACTLY ({18:16, 20:2})** — both channels non-amplifying; mixed/ladder ratio 18/7 = 2.6× scale-INVARIANT; open enemy = native dense words at s=32 (GPU search) | (console) |

Stage 12's s=32 continuation (construct-and-decode, q-decay cells, accident
tail) runs on the pod: `vanish/gpu/RUNBOOK_DECODE.md`, with pre-registered
prediction 17,678,835 for the constructed multiplicative word.

## Shared code

`trajectories.py` doubles as the library for the arc (`pencil_seed`,
`greedy_traj` with O(n·L) exact flip scoring, e₁ stats) — stages 7–11 import
it; run everything from this directory.
