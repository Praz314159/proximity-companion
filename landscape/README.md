# landscape/ — the beyond-Johnson extremal landscape program

**Question:** what are the words with the largest lists beyond the Johnson
radius on smooth-domain RS codes, and what bounds them?
**Answer (as of 2026-07-21):** the extremal words are **top buckets** (frozen
e_r(S) = ∏S ∈ μ_s), with the proven closed form w = x^{r−1} − (−1)^{r+1}λx^{s−1}
(Theorem B_mult); every word is a syndrome-hyperplane cut, the radius axis is
clique counting, and top-cut optimality is certified through the 5-sparse
strata at s = 16. The fold tower is empirically exact at the doubled scale
(810→810, 18→18). Open core: the singleton-heavy lemma (C′'s one unproven
ingredient) + uniformity in s. See `TOP-CUT-2026-07-21.md` and
`FOLD-TRANSFER-2026-07-21.md`.

**Layout:** active frontier scripts live here; the completed discovery arc
(stages 1–13) and the superseded certification drivers (stages 20–21, now
pinned in `../suite/s16`) are frozen in `archive/` with their outputs.
Re-runnable claims are pinned in the suite: `s15` (theorem gate), `s16`
(certification kernel pins), `s17` (zoo family pins), `s18` (SH-reduction
chain pins).

Companion notes: `notes/proximity_clean/STRATEGY-2026-07-15.md` (superseded in
part), `DESCENT-2026-07-15.md` (current). Artifact: trajectory anatomy
(`../viz/trajectory_anatomy.html`).

## The arc, stage by stage

| stage | script | question | key result | output |
|---|---|---|---|---|
| 1 discovery | `archive/exp_s16_discovery.py` | do unbiased searches find buckets? | 640 anneals rediscover the 70-bucket; bimodal gap | `s16_discovery.json` |
| 2 coverage | `archive/exp_s16_rate_half.py` | can sampling characterize extremizers? | 600 runs → 600 distinct attractors; coverage ≈ 0 | `s16_rate_half.json` |
| 3 convergence | `archive/sweep.py` | was "buckets win" an artifact? | YES — converged climbs beat buckets 10–20× beyond Johnson | `sweep_s16.json` |
| 4 phase map | `archive/map_capacity.py` | where does bucket-extremality fail? | exactly at Johnson, both rates | `map_capacity.json` |
| 5 structure probe | `archive/structure_probe.py` | are extremizers structured? | "structureless" — WRONG, see stage 10 (probe missed e_t) | (log) |
| 6 dynamics | `archive/trajectories.py` | what do climbs look like? | bucket basin = binomial ladder; entropy basin = ×2 doubling; basins disjoint | `trajectories.json` |
| 7 descent lemmas | `archive/descent_verify.py` | L1a/b/c identities (through-point bijection, carry, neighbor-sum) | ALL PASS, brute-force seamed at p=17; rung ineq M_t(n,k) ≤ (n/t)M_{t−1}(n−1,k−1) | (log) |
| 8 growth law | `archive/l2_slices.py` | growth factor + K-ladder | growth ≈ n/(n−t); rungs tight <1%; recursion certifies under-convergence | `l2_slices.json` |
| 9 prime axis | `archive/rung_vs_p.py` | does the max depend on p / accidents? | NO: K = 808–810 at all 12 primes incl. all 5 accident primes (mean swings 660×) | `rung_vs_p.json` |
| 10 design extraction | `archive/design_extract.py` | is it the same object across primes? | identical hypergraph (dihedral-canonical), complement-closed, Aut = 16 | `design_extract.json` |
| 11 identification | `archive/verify_gs.py` | generating rule? | **Graham–Sloane / frozen ∏A**; 810 = N₄(16,8); 715 = C(16,9)/16; μ₁₅/F₆₁ out-of-sample → 429 ✓ | (log) |
| 12 q-decay + rank test | (inline, session 2026-07-15) | does the family extend to q ≥ 2? | NO: all double-frozen classes have kernel = code exactly; q-decay 810 → 14 → ≲6 | memory + DESCENT note |
| 13 hybrid ladder | `archive/hybrid_rank.py` | third mechanism at q ≥ 2? | multiplicative ladder: fold + frozen product; K(32,16,18) ≥ 715, kernel k+2^a | `hybrid_rank.log` |
| 14 **theorem** | `verify_theorem_b_mult.py` | prove the design | **Theorem B_mult PROVEN: w = x^k − γx^{s−1}, D_T = 1 − ζ^{c−ΣT}**; = solved words at s=16/32; F₃₁ anomaly resolved; q-axis = cliques of syndrome hyperplane cuts (T1–T9 all pass) | `THEOREM-B-MULT-2026-07-21.md` |
| 15 hyperplane zoo | `census_cut_families.py` + `_zoo2.py` | other families beyond additive/mult? | **YES: e₄(S̄)=0 → 266 codewords (word x¹¹, p-free, 298@97) + ratio e₆=ρe₂ → 204**; RANSAC max = distance-1 words (cut 6435, L=1 — multiplicity trap); top cut 810 unbeaten; clique identity verified live | `census_cut_families/profiles .json` |
| 16 depth census | `census_family_depth.py` | do the new families carry depth? | **NO: e₄ and ratio have 0 genuine 9-cliques (all p)**; depth-2 order: mult fold-ladder **7** (agreement 10, p-independent incl. 97 — accident-immune) > additive C.5 **3** (→5 at 97, accident-susceptible) > zoo 0/1; supports C′ | (console) |
| 17 top-cut attempt | `verify_dilation_identity.py` | prove top-cut optimality | **dilation-averaging identity (exact): \|Z(b)\| = (1/s)Σ_S #μ_s-roots of P_S**; affine stratum ≤ 6435 tight (= distance-1 words); binomial {0,s/2} stratum CLOSED all p (max 810 = top word); {0,j} → classical bucket per coordinate; reduced core = ≥3-sparse root-count lemma (Lam–Leung territory) | `TOP-CUT-2026-07-21.md` |
| 18 reduced lemma | `census_linear_stratum.py` | census + level descent | Reduced Lemma holds everywhere probed (max 810, runner-up 698); T2′ proven 28/28; degenerate loci classified (odd → antipodal 70, fold recursion; top-coord → ∅; NEW loci D(2,4)=34 w/ forced e₆=0, D(2,6)=70 ≠ antipodal) | (console) |
| 19 nondeg mass | `census_ratio_plane.py` | last estimate | **ratio-plane reformulation: nondeg cut = mass on one line**; census 56 supports ×2 primes identical: B₂ = 64, max line mass **628 = 698 − 70** (the (2,6) axis); estimate holds w/ margin, remainder = finite enumeration + CRT certification | (console) |
| 20 **certified** | `archive/topcut_certify.py` (pins → `../suite/s16`) | exhaustive trinomial certification | transfer lemma (mod-p max ≥ char-0 max) + ALL lines/strata at 257/113/97: **global max 698 everywhere (= ratio family); THEOREM: top-cut optimality for all ≤3-sparse words, unique max 810 = top word**; 762 double-count bug caught by decode cross-check | `topcut_certify.json` |
| 21 **4-sparse** | `archive/topcut_certify4.py` (pins → `../suite/s16`) | exhaustive 4-sparse (planes) | raw cut violated (48 planes to **3074 = antipodal-pair bumps**, structural) but ALL exceeders decode to L ≤ 172 → **THEOREM: ≤4-sparse top-cut optimality as L-statement (unique max 810)**; correct invariant = codeword count, monsters = near-code riders | `topcut_certify4.json` |
| 22 **5-sparse** | `certify_sparse5.py` | close the next stratum | all 56 supports exhaustive @97 in ~19min; 8 exceeders = ALL known monsters (3074→L=72, 1336→L=50); **≤5-sparse L-certification HOLDS**; 3 strata, zero new families → dense bulk is where the action is | (console) |
| 23 **n-scaling** | `probe_fold_scaling.py` | the decisive C′ probes at the doubled scale | **(32,14,16)@KB: composed fold-ladder → L = 810 EXACTLY (agreement 16, zero excess, FT-2 saturated at equality); (32,14,18)@65537: composed 18-word → L = 18 EXACTLY ({18:16, 20:2})** — both channels non-amplifying; mixed/ladder ratio 18/7 = 2.6× scale-INVARIANT; open enemy = native dense words at s=32 (GPU search) | (console) |
| 26 **q-axis census** | `census_zoo_depth.py` | first systematic depth data | fold-ladder aligned-cell law L = N_max(s/2, r') EXACT at every prime for s = 12/16/20 (3/7/22); **BROKEN at s=24: 76 = 66 pure + 10 transverse words, all (F,Sg)=(4,6) with singletons = unions of two inscribed TRIANGLES (closed under order-3 rotation)** → multi-tower revision of C′: one fold tower per prime divisor of s; self-similar core = union of towers; pre-registration for s=32 (2-power): zero transverse excess at aligned cells; depth accidents: p=17 (194→486), p=41, p=73 | `census_zoo_depth.json` |
| 25 **zoo scaling** | `census_zoo_scaling.py` | full-spectrum prime census | four accident laws: orbit quantization (2095/2095), volume envelope C(s,s/2)/(sp), thin arithmetic tail, sliding collapse at P*(s) = C(s,r)/s; e1 = Lam–Leung series; inversion symmetry; quarter-fold coordinate series | `census_zoo_scaling.json` + Accident Atlas artifact |
| 24 **SH reduction** | `verify_sh_reduction.py` (pins → `../suite/s18`) | prove the singleton-heavy lemma | **SH count ≤ antipodal-stratified rung-cut occupancy (THEOREM): #class(F) ≤ Z^(F)/C(t−2F, r−2F)**; deficit-1 pencil dictionary (SH codewords = rich level sets of derived words ψ_Y) + stratum identity Z^(m) = Σ_Y ψ-collisions (exact, 180=180 @65537, 69=69 @97); master inequality: all unproven content now rung-level (= SBC); SH itself still open | `SH-REDUCTION-2026-07-22.md` |

Stage 12's s=32 continuation (construct-and-decode, q-decay cells, accident
tail) runs on the pod: `vanish/gpu/RUNBOOK_DECODE.md`, with pre-registered
prediction 17,678,835 for the constructed multiplicative word.

## Shared code

The former shared helpers (`trajectories.py`'s pencil/greedy/e₁-stats,
the e-vector/cloud/linalg builders) are now vanish bindings
(`optimize_word`, `pencil_seed`, `decode_profile`, `moment_cloud`,
`e_syms`, `nullspace_mod`, ...) — issues #10/#11. Archived stages import
`archive/trajectories.py` and run from `archive/`.
