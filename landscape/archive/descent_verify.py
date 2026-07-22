"""Numerical verification of the L1 lemma stack (the descent route to the defense).

Notation: RS[F_p, D, k], n = |D|; Lam_t(w) = {codewords c : agr(c,w) >= t},
L_t(w) = |Lam_t(w)|; L_{=t} = members at agreement exactly t.

L1a (through-point recursion, EXACT bijection, any w, any x):
    {c in Lam_t(w) : c(x) = w(x)}  <-->  Lam'_{t-1}(w')
    on RS[F_p, D\\{x}, k-1], via  f(y) = w(x) + (y-x) h(y),
    w'(y) = (w(y) - w(x)) / (y - x).
    Corollary: full occupancy at x  =>  L_t(w) = L'_{t-1}(w')  (parameter
    recursion (n,k,t) -> (n-1,k-1,t-1)).

L1b (carry bound): for any x, v != w(x):
    L_t(w^{x->v}) >= L_t(w) - D_t(w,x),
    D_t(w,x) := #{c : agr(c,w) = t, c(x) = w(x)}.
    Identity: sum_x D_t(w,x) = t * L_{=t}(w).
    Also: Lam_t(w^{x->v}) is EXACTLY computable from the (t-1)-pool of w.

L1c (neighbor-sum formula + chained sup bound):
    S(w) := sum_{x in D} sum_{v != w(x)} L_{t+1}(w^{x->v})
          = sum_{c : agr(c,w) >= t} T(agr(c,w)),
    T(j) = (n-j)*1[j>=t] + (n-j)(p-2)*1[j>=t+1] + j(p-1)*1[j>=t+2].
    Chain: (n-t) * L_{=t}(w) <= S(w)
      =>   L_t(w) <= L_{t+1}(w) + S(w)/(n-t)
      =>   M_t    <= M_{t+1} * (1 + n(p-1)/(n-t))          (sup recursion).

Seam discipline: every formula is verified against brute force at p=17
(where all n(p-1)=256 neighbor decodes are cheap) BEFORE being used at
p=65537 on real extremizers.
"""
import numpy as np
import vanish

P_SMALL, P_BIG, S = 17, 65537, 16


def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def decode(p, dom, k, w, t):
    return vanish.list_decode(p, list(dom), k, [int(v) for v in w], t)


def agreements(members, w):
    W = np.array(w, dtype=np.int64)
    return [(np.array(c, dtype=np.int64) == W).sum() for c in members]


def flip(w, i, v):
    w2 = list(w)
    w2[i] = int(v)
    return w2


# ------------------------------------------------------------------ L1a ----
def lift_word(p, dom, x, wx, wprime):
    """w(y) = wx + (y - x) * w'(y) on D (w(x) = wx); w' lives on D\\{x}."""
    w, j = [], 0
    for y in dom:
        if y == x:
            w.append(wx % p)
        else:
            w.append((wx + (y - x) * wprime[j]) % p)
            j += 1
    return w


def descend_word(p, dom, x, w):
    """w'(y) = (w(y) - w(x)) / (y - x) on D\\{x}."""
    wx = w[dom.index(x)]
    return [((w[i] - wx) * modinv(dom[i] - x, p)) % p
            for i in range(len(dom)) if dom[i] != x]


def check_l1a(p, dom, k, t, w, x, label):
    """Bijection count: through-point members of Lam_t(w) == L'_{t-1}(w')."""
    dom15 = [y for y in dom if y != x]
    xi = dom.index(x)
    members = decode(p, dom, k, w, t)
    through = [c for c in members if c[xi] == w[xi]]
    wp = descend_word(p, dom, x, w)
    down = decode(p, dom15, k - 1, wp, t - 1)
    # exact set match: lift each h in `down`, compare against `through`
    lifted = {tuple(lift_word(p, dom, x, w[xi], h)) for h in down}
    ok = lifted == {tuple(c) for c in through}
    print(f"  L1a [{label}] L_t={len(members)} through-point={len(through)} "
          f"L'_{{t-1}}={len(down)} bijection={'PASS' if ok else 'FAIL'}")
    assert ok
    return len(members), len(through)


# ------------------------------------------------------------------ L1b ----
def check_l1b(p, dom, k, t, w, label, n_samples=60, seed=0):
    n = len(dom)
    members = decode(p, dom, k, w, t)
    ag = agreements(members, w)
    L = len(members)
    Lt_exact = sum(1 for a in ag if a == t)
    # identity sum_x D_t(w,x) = t * L_{=t}
    D = [sum(1 for c, a in zip(members, ag) if a == t and c[i] == w[i])
         for i in range(n)]
    assert sum(D) == t * Lt_exact, "carry identity failed"
    # pool-exactness + inequality on sampled neighbors
    pool = decode(p, dom, k, w, max(t - 1, k))
    pag = agreements(pool, w)
    rng = np.random.default_rng(seed)
    worst = None
    for _ in range(n_samples):
        i = int(rng.integers(0, n))
        v = int(rng.integers(0, p))
        if v == w[i]:
            continue
        direct = decode(p, dom, k, flip(w, i, v), t)
        from_pool = [c for c, a in zip(pool, pag)
                     if a - (c[i] == w[i]) + (c[i] == v) >= t]
        assert len(direct) == len(from_pool), "pool-exactness failed"
        assert len(direct) >= L - D[i], "carry inequality failed"
        slack = len(direct) - (L - D[i])
        if worst is None or slack < worst:
            worst = slack
    print(f"  L1b [{label}] L={L} L_={{t}}={Lt_exact} sum(D)=t*L_= PASS; "
          f"{n_samples} neighbors: pool-exact PASS, carry ineq PASS "
          f"(min slack {worst})")


# ------------------------------------------------------------------ L1c ----
def neighbor_sum_formula(p, n, t, ag):
    """S(w) from one decode: sum of T(j) over members with j >= t."""
    S = 0
    for j in ag:
        if j < t:
            continue
        T = (n - j) * (1 if j >= t else 0)
        T += (n - j) * (p - 2) * (1 if j >= t + 1 else 0)
        T += j * (p - 1) * (1 if j >= t + 2 else 0)
        S += T
    return S


def check_l1c_brute(p, dom, k, t, w, label):
    """Brute force S(w) by decoding ALL n(p-1) neighbors at t+1 (small p)."""
    n = len(dom)
    members = decode(p, dom, k, w, t)   # agr >= t suffices for the formula
    ag = agreements(members, w)
    S_formula = neighbor_sum_formula(p, n, t, ag)
    S_brute = 0
    for i in range(n):
        for v in range(p):
            if v == w[i]:
                continue
            S_brute += len(decode(p, dom, k, flip(w, i, v), t + 1))
    Lt_exact = sum(1 for a in ag if a == t)
    ok = S_formula == S_brute
    chain_ok = (n - t) * Lt_exact <= S_brute
    print(f"  L1c [{label}] S_formula={S_formula} S_brute={S_brute} "
          f"{'PASS' if ok else 'FAIL'}; chain (n-t)L_= <= S: "
          f"{'PASS' if chain_ok else 'FAIL'} "
          f"({(n - t) * Lt_exact} <= {S_brute})")
    assert ok and chain_ok


def check_l1c_big(p, dom, k, t, w, label):
    """At big p: formula-based S(w), chain inequality + slack report."""
    n = len(dom)
    members = decode(p, dom, k, w, t)
    ag = agreements(members, w)
    L = len(members)
    Lt_exact = sum(1 for a in ag if a == t)
    Lt1 = sum(1 for a in ag if a >= t + 1)
    S = neighbor_sum_formula(p, n, t, ag)
    bound = Lt1 + S / (n - t)
    print(f"  L1c [{label}] L_t={L} L_{{t+1}}={Lt1} S={S} "
          f"chain bound L_t <= {bound:.1f}  "
          f"(slack factor {bound / max(L, 1):.2f}x) "
          f"{'PASS' if L <= bound else 'FAIL'}")
    assert L <= bound


# ------------------------------------------------------------------ main ---
if __name__ == "__main__":
    print("=" * 72)
    print(f"SEAM CHECKS at p={P_SMALL} (brute force over all neighbors)")
    print("=" * 72)
    dom = list(vanish.subgroup(P_SMALL, S))
    k, t = 7, 8
    rng = np.random.default_rng(1)
    words = {
        "bucket x^8": [pow(x, 8, P_SMALL) for x in dom],
        "random#1": [int(v) for v in rng.integers(0, P_SMALL, S)],
        "random#2": [int(v) for v in rng.integers(0, P_SMALL, S)],
    }
    for lab, w in words.items():
        check_l1a(P_SMALL, dom, k, t, w, dom[0], lab)
        check_l1b(P_SMALL, dom, k, t, w, lab, n_samples=40)
        check_l1c_brute(P_SMALL, dom, k, t, w, lab)

    print("=" * 72)
    print(f"REAL-SCALE CHECKS at p={P_BIG}")
    print("=" * 72)
    dom = list(vanish.subgroup(P_BIG, S))
    # reproduce the 800-extremizer (greedy from pencil seed 0, k7 t8)
    import trajectories as T
    seedw = T.pencil_seed(P_BIG, dom, 7, 5, np.random.default_rng(0))
    wext, steps = T.greedy_traj(P_BIG, dom, 7, 8, seedw)
    print(f"extremizer rebuilt: L={steps[-1]['L']} maxfr={steps[-1]['maxfr']}")
    wbkt = [pow(x, 8, P_BIG) for x in dom]

    for lab, w in [("extremizer-800", wext), ("bucket-70", wbkt)]:
        check_l1a(P_BIG, dom, 7, 8, w, dom[0], lab)
        check_l1b(P_BIG, dom, 7, 8, w, lab, n_samples=30)
        check_l1c_big(P_BIG, dom, 7, 8, w, lab)

    # L1a corollary in the LIFT direction: build a (15,6,7)-extremizer,
    # lift to (16,7,8), measure through-point vs total (full occupancy?)
    print("-" * 72)
    print("LIFT experiment: (n-1,k-1,t-1)-extremizer lifted to (n,k,t)")
    x0 = dom[0]
    dom15 = dom[1:]
    seedw = T.pencil_seed(P_BIG, dom15, 6, 5, np.random.default_rng(3))
    wp, steps15 = T.greedy_traj(P_BIG, dom15, 6, 7, seedw)
    print(f"  15-point extremizer: L'_7 = {steps15[-1]['L']}")
    wlift = lift_word(P_BIG, dom, x0, 0, wp)
    Lfull, Lthrough = check_l1a(P_BIG, dom, 7, 8, wlift, x0, "lifted")
    print(f"  lifted word: L_8 = {Lfull}, through-point = {Lthrough}, "
          f"excess (members NOT through (x, w_x)) = {Lfull - Lthrough}")
    print(f"  native (16,7,8) extremizer for comparison: L = {steps[-1]['L']}")
    print("ALL CHECKS PASSED")
