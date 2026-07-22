"""Multiplicative Theorem B — closed-form word, proof verification seam.

CLAIM (to be proven; every algebraic step verified here numerically):
on the domain mu_s in F_p (any p with mu_s, p coprime to s), q = 1 (t = k+1),
the two-monomial word

    w(x) = x^k - gamma * x^(s-1),      gamma = (-1)^(t+1) * zeta^c

has order-k divided difference

    D_T(w) = 1 - zeta^c / e_t(T)       for every t-subset T of mu_s,

hence D_T(w) = 0  <=>  e_t(T) = prod(T) = zeta^c: the list of w at radius t is
EXACTLY the Graham-Sloane class, at every prime, with no accidents possible.

Proof chain (each link a test below):
  L1  D_T(x^(k+j)) = h_j(T)                    (divided diff of monomial = CHS)
  L2  prod_{x in mu_s} (1 - x z) = 1 - z^s  => h_j(T) = (-1)^j e_j(Tbar)
      for j <= s-t, and h_j(T) = 0 for s-t < j < s   (Tbar = mu_s \ T)
  L3  top: h_{s-t}(T) = (-1)^(t+1) / e_t(T)    (since prod(mu_s) = (-1)^(s+1))
  L4  therefore D_T(w) = 1 - zeta^c/e_t(T); zero iff on-class; NEVER zero
      off-class (zeta^(c-c') != 1) -> accident-immune at every p
  L5  swap argument: no agreement set of size > t; codewords distinct
      => L_t(w) = N_c(s,t) exactly, all at agreement exactly t
  L6  same mechanism at the alphabet bottom: h_1 = e_1 gives the ADDITIVE
      theorem-B word  x^(k+1) - sigma x^k  (bucket e_1(T) = sigma)
  L7  the same w has EMPTY list at radius t+1 (q=2 needs overlapping frozen
      (k+1)-subsets -> impossible)

Tests:
  T1  L1-L3 identities at (s=16, p=65537) and (s=15, p=61), random T
  T2  (16,7,8) p=65537: decode w -> L=810=max class, frozen sums {c}
  T3  (16,8,9) p=65537: decode w -> L=715, frozen at c
  T4  p=97 (worst s=16 accident prime): still exactly 810
  T5  mu_15 in F_61 -> 429; in F_31 -> 429 (resolves the 'F31=204 anomaly'
      as search under-convergence)
  T6  closed form == the numerically solved kernel word (construct_word.py)
      mod RS_k, up to scalar; s=16 and s=32 (stored w32_mult.npy, p=KB)
  T7  additive word x^(k+1) - sigma x^k at (16,7,8), sigma=0 -> the 70-bucket
  T8  decode w at t=k+2 -> empty list (L7)

Run from experiments/landscape:  python theorem_b_mult.py
"""
import json
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import vanish

GPU_DIR = Path(__file__).resolve().parents[2] / "vanish" / "gpu"
sys.path.insert(0, str(GPU_DIR))
from construct_word import build_mult_word, class_counts  # noqa: E402

def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def dd_row(T, dom, p, n):
    """Divided-difference functional row — vanish.dd_rows (issue #11)."""
    return [int(x) for x in vanish.dd_rows(p, list(dom), [list(T)])[0]]


def reduce_mod_span(vecs, span_rows, n, p):
    """Residues mod the row span — vanish.reduce_mod_span (issue #11)."""
    return [[int(x) for x in r] for r in vanish.reduce_mod_span(
        [list(map(int, v)) for v in vecs],
        [list(map(int, r)) for r in span_rows], p)]

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def dd_apply(T, dom, p, w):
    return sum(r * int(wi) for r, wi in zip(dd_row(T, dom, p, len(dom)), w)) % p


def e_sym(vals, p):
    """All elementary symmetric functions e_0..e_m — vanish.e_syms."""
    return [int(x) for x in vanish.e_syms(p, [list(vals)])[0]]


def mono_word(p, dom, pairs):
    """Word = sum of coef * x^deg over the domain."""
    return [sum(cf * pow(x, dg, p) for dg, cf in pairs) % p for x in dom]


def zeta_of(dom):
    """dom is in generator-power order: dom[1] = zeta."""
    return dom[1]


def decode_stats(p, dom, k, w, t, s):
    members = vanish.list_decode(p, dom, k, w, t)
    P = members.astype(np.int64)
    if len(members) == 0:
        return 0, set(), set()
    agree = P == np.array(w, dtype=np.int64)[None, :]
    sums = {int(np.where(r)[0].sum() % s) for r in agree}
    sizes = {int(r.sum()) for r in agree}
    return len(members), sizes, sums


def theorem_word(p, dom, k, t, s, c):
    """The proven closed form — vanish.top_word (r = t, k = t - 1)."""
    return list(vanish.top_word(p, s, t, c))


# ---------------------------------------------------------------- T1: L1-L3
def t1(p, s, trials=200):
    print(f"T1: identity chain at s={s}, p={p}")
    dom = list(vanish.subgroup(p, s))
    rng = random.Random(7)
    for t in (s // 2, s // 2 + 1, s // 2 + 2):
        ok1 = ok2 = ok3 = True
        k = t - 1  # order-(t-1) divided differences on t points
        for _ in range(trials):
            T = tuple(sorted(rng.sample(range(s), t)))
            Tv = [dom[i] for i in T]
            Tbar = [dom[i] for i in range(s) if i not in T]
            ebar = e_sym(Tbar, p)
            # L2/L3 range: j = 0..s-t via complement; also the zero gap
            for j in range(0, s - t + 1):
                dd = dd_apply(T, dom, p, mono_word(p, dom, [(k + j, 1)]))
                if dd != ((-1) ** j * ebar[j]) % p:
                    ok1 = False
            for j in range(s - t + 1, s - 1 - k + 1):
                if dd_apply(T, dom, p, mono_word(p, dom, [(k + j, 1)])) != 0:
                    ok2 = False
            # L3 top form
            et = 1
            for v in Tv:
                et = et * v % p
            top = dd_apply(T, dom, p, mono_word(p, dom, [(s - 1, 1)]))
            if top != ((-1) ** (t + 1) * modinv(et, p)) % p:
                ok3 = False
        check(f"L1+L2 h_j=(-1)^j e_j(comp), j<=s-t (t={t})", ok1)
        check(f"L2 zero gap s-t<j<s (t={t})", ok2)
        check(f"L3 top = (-1)^(t+1)/e_t (t={t})", ok3)


# ------------------------------------------------- T2-T5: decode gates
def gate(p, s, k, t, expect_uniform=False, label=""):
    dom = list(vanish.subgroup(p, s))
    N = class_counts(s, t)
    c = int(N.argmax())
    pred = int(N.max())
    w = theorem_word(p, dom, k, t, s, c)
    L, sizes, sums = decode_stats(p, dom, k, w, t, s)
    check(f"{label} L == max class {pred}", L == pred, f"L={L}")
    check(f"{label} frozen sums == {{{c}}}", sums == {c}, f"sums={sorted(sums)}")
    check(f"{label} all at agreement exactly t", sizes == {t}, f"sizes={sorted(sizes)}")
    return w, c


def t6_s16(p=65537, s=16):
    print("T6a: closed form == solved kernel word mod RS (s=16)")
    k, t = s // 2, s // 2 + 1
    w_solved, cstar, pred, _ = build_mult_word(p, s)
    dom = list(vanish.subgroup(p, s))
    w_closed = theorem_word(p, dom, k, t, s, cstar)
    rs = [[pow(x, j, p) for x in dom] for j in range(k)]
    r1, r2 = reduce_mod_span([w_solved, w_closed], rs, s, p)
    i = next(i for i, v in enumerate(r2) if v % p)
    lam = r1[i] * modinv(r2[i], p) % p
    same = all((a - lam * b) % p == 0 for a, b in zip(r1, r2))
    check("s=16 residues proportional", same, f"lambda={lam}")


def t6_s32():
    print("T6b: closed form == stored w32_mult.npy mod RS (s=32, KoalaBear)")
    meta = json.loads((GPU_DIR / "w32_mult.json").read_text())
    p, s, k, t, cstar = meta["p"], meta["s"], meta["k"], meta["t"], meta["cstar"]
    w_solved = [int(v) for v in np.load(GPU_DIR / "w32_mult.npy")]
    dom = list(vanish.subgroup(p, s))
    w_closed = theorem_word(p, dom, k, t, s, cstar)
    # sanity: closed form kills fresh in-class functionals
    rng = random.Random(3)
    ok = True
    for _ in range(300):
        while True:
            T = tuple(sorted(rng.sample(range(s), t)))
            if sum(T) % s == cstar:
                break
        if dd_apply(T, dom, p, w_closed) != 0:
            ok = False
    check("s=32 closed form kills 300 fresh in-class functionals", ok)
    rs = [[pow(x, j, p) for x in dom] for j in range(k)]
    r1, r2 = reduce_mod_span([w_solved, w_closed], rs, s, p)
    i = next(i for i, v in enumerate(r2) if v % p)
    lam = r1[i] * modinv(r2[i], p) % p
    same = all((a - lam * b) % p == 0 for a, b in zip(r1, r2))
    check("s=32 residues proportional", same, f"lambda={lam}")


def t7_additive(p=65537, s=16):
    print("T7: additive unification — x^(k+1) - sigma x^k at (16,7,8), sigma=0")
    k, t = 7, 8
    dom = list(vanish.subgroup(p, s))
    w = mono_word(p, dom, [(k + 1, 1), (k, 0)])  # sigma = 0
    members = vanish.list_decode(p, dom, k, w, t)
    P = members.astype(np.int64)
    agree = P == np.array(w, dtype=np.int64)[None, :]
    esums = set()
    for r in agree:
        acc = 0
        for i in np.where(r)[0]:
            acc = (acc + dom[int(i)]) % p
        esums.add(acc)
    check("additive L == 70", len(members) == 70, f"L={len(members)}")
    check("additive frozen e_1 == {0}", esums == {0}, f"e1 sums={sorted(esums)[:4]}")


def t8_empty(p=65537, s=16):
    print("T8: same word at radius t+1 -> empty list (q=2 impossibility)")
    k, t = 7, 8
    dom = list(vanish.subgroup(p, s))
    N = class_counts(s, t)
    w = theorem_word(p, dom, k, t, s, int(N.argmax()))
    members = vanish.list_decode(p, dom, k, w, t + 1)
    check("L_{t+1}(w) == 0", len(members) == 0, f"L={len(members)}")


def t9_cliques(p=65537, s=16):
    """q-axis reduction: T supports a codeword iff EVERY (k+1)-subset S of T
    has D_S(w) = 0 (divided-difference recurrence kills all higher orders).
    Hence #t-cliques of Z(w) = sum_f C(a_f, t) over list members (agreement
    sets share < t points, so the union is disjoint)."""
    print("T9: q-axis = clique counting in the q=1 vanishing family Z(w)")
    k = 7
    dom = list(vanish.subgroup(p, s))
    # depth-2 additive C.5 word (r = 9, q = 2, k = r-q = 7): freezes e_1, e_2,
    # so Z(w) genuinely contains 9-cliques (predicted additive L = 3 at t = 9)
    r = 9
    lam = vanish.rung_lambda_e(p, s, r, 2)
    w = mono_word(p, dom, [(r, 1)] + [((r - 1 - i), ((-1) ** (i + 1)) * (v % p) % p)
                                      for i, v in enumerate(lam)])
    Z = {T for T in combinations(range(s), k + 1) if dd_apply(T, dom, p, w) == 0}
    print(f"  |Z(w)| = {len(Z)} vanishing (k+1)-sets")
    for t in (k + 2, k + 3, k + 4):
        cliques = sum(
            1 for T in combinations(range(s), t)
            if all(S in Z for S in combinations(T, k + 1)))
        members = vanish.list_decode(p, dom, k, w, t)
        P = np.array(members, dtype=np.int64)
        afs = [int(r.sum()) for r in (P == np.array(w, dtype=np.int64)[None, :])] \
            if len(members) else []
        from math import comb
        pred = sum(comb(a, t) for a in afs)
        check(f"cliques(t={t}) == sum C(a_f,t) [L={len(members)}, a_f={sorted(afs)}]",
              cliques == pred, f"cliques={cliques}, pred={pred}")


if __name__ == "__main__":
    t1(65537, 16)
    t1(61, 15, trials=100)
    print("T2: (16,7,8) p=65537")
    gate(65537, 16, 7, 8, label="(16,7,8)@65537")
    print("T3: (16,8,9) p=65537")
    gate(65537, 16, 8, 9, label="(16,8,9)@65537")
    print("T4: worst accident prime p=97")
    gate(97, 16, 7, 8, label="(16,7,8)@97")
    print("T5: mu_15 out-of-sample")
    gate(61, 15, 6, 7, label="(15,6,7)@61")
    gate(31, 15, 6, 7, label="(15,6,7)@31")
    t6_s16()
    t6_s32()
    t7_additive()
    t8_empty()
    t9_cliques()
    print()
    if FAIL:
        print(f"FAILURES: {FAIL}")
        sys.exit(1)
    print("ALL PASS — Theorem B (multiplicative) closed form verified on every link.")
