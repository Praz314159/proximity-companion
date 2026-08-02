"""Stage 62 — rung 3 (64 -> 32) of Hypothesis J computed, and
the growth laws (thm:danger-reduction instances, notes
sec:induction-draft).

Danger-strata counts at the sign-flip (64, 32), by the s-uniform
reduction (product condition + unit equation + trace law):

  J_16 = P(64) + N(64) = 9,392,085 + 26,084 = 9,418,169
    P = #{15-subsets of Z_32 minus 0 summing to 16} (DP);
    N = #solutions of 8(1 + prod y) = prod(1 - y) over 16-subsets
    of mu_32 minus {1} (MITM, every hit verified EXACTLY in
    Z[zeta_32]; completeness: exact solutions survive mod p).
  J_15 = 0 by the trace law (e_15 = -1 and Re(e_1 - e_2 + ... +
    e_7) = -3): the penultimate stratum DIES OUT at rung 3
    (2 -> 10 -> 0), a torsion die-out.

Growth laws across rungs (16/32/64): N = 8, 94, 26,084 with
log N / log(ensemble) = 0.58, 0.52, 0.52 (the square-root law);
N/P = 1.6, 0.23, 0.0028 -> the product condition dominates:
J_top = (1 + o(1)) * census bin — Hypothesis J at the extremal
word with constant tending to ONE.
"""
import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', 'empirics'))
from analysis.toolkit import negamul as _tk_negamul  # noqa: E402
import itertools, math, cmath, sys
import numpy as np

# ---- P(64): #{15-subsets of Z_32 minus 0 summing to 16 mod 32} ----
dp = [[0]*32 for _ in range(16)]
dp[0][0] = 1
for e in range(1, 32):
    for j in range(14, -1, -1):
        for s_ in range(32):
            if dp[j][s_]:
                dp[j+1][(s_+e) % 32] += dp[j][s_]
P64 = dp[15][16]
print("P(64) =", P64, flush=True)

# ---- N(64): 8(1+prod y) = prod(1-y), 16-subsets of mu_32\{1} ----
def n_unit(p, subgroup_gen=None):
    sys.path.insert(0, "/Users/prashanth/Dev/Research/cryptography/proximity_explorations/experiments")
    import vanish
    dom = vanish.subgroup(p, 32)
    H1, H2 = list(range(1, 16)), list(range(16, 32))
    def half(hexp):
        n = len(hexp)
        q = np.zeros(1 << n, dtype=np.uint64)
        size = np.zeros(1 << n, dtype=np.int8)
        esum = np.zeros(1 << n, dtype=np.int16)
        q[0] = 1
        vals = [(1 - dom[e]) % p for e in hexp]
        for m in range(1, 1 << n):
            b = m & -m; i = b.bit_length() - 1; r = m ^ b
            q[m] = (q[r] * np.uint64(vals[i])) % np.uint64(p)
            size[m] = size[r] + 1
            esum[m] = (esum[r] + hexp[i]) % 32
        g = {}
        for j in range(n + 1):
            sj = size == j
            for s_ in range(32):
                sel = sj & (esum == s_)
                if sel.any():
                    g[(j, s_)] = (q[sel],
                                  np.arange(1 << n)[sel])
        return g
    g1, g2 = half(H1), half(H2)
    hits = []
    for (j1, s1), (q1, m1) in g1.items():
        for s2 in range(32):
            got = g2.get((16 - j1, s2))
            if got is None: continue
            q2, m2 = got
            sig = (s1 + s2) % 32
            tgt = 8 * (1 + dom[sig]) % p
            if tgt == 0: continue
            # hash q2 -> indices
            order = np.argsort(q2)
            q2s = q2[order]
            need = (np.uint64(tgt) *
                    np.array([pow(int(x), p - 2, p) for x in q1],
                             dtype=np.uint64)) % np.uint64(p)
            pos = np.searchsorted(q2s, need)
            for i, po in enumerate(pos):
                pp2 = po
                while pp2 < len(q2s) and q2s[pp2] == need[i]:
                    hits.append((int(m1[i]),
                                 int(m2[order[pp2]])))
                    pp2 += 1
    return hits, H1, H2

hits1, H1, H2 = n_unit(2130706433)
print("N(64) mod p1:", len(hits1), flush=True)

# exact verification in Z[zeta_32] (half = 16)
HALF = 16
def negamul(u, v):
    return _tk_negamul(u, v, HALF)
def zpow(e):
    c = [0] * HALF
    e %= 32
    if e < HALF: c[e] += 1
    else: c[e - HALF] -= 1
    return c
def one_minus_z(e):
    c = zpow(e)
    return [(1 if i == 0 else 0) - c[i] for i in range(HALF)]

exact = 0
for m1, m2 in hits1:
    exps = [H1[t] for t in range(15) if (m1 >> t) & 1] + \
           [H2[t] for t in range(16) if (m2 >> t) & 1]
    prodexp = sum(exps) % 32
    # LHS 8(1 + zeta^prodexp), RHS prod(1 - zeta^e)
    lhs = [8 * ((1 if i == 0 else 0) + zpow(prodexp)[i])
           for i in range(HALF)]
    rhs = [1] + [0] * (HALF - 1)
    for e in exps:
        rhs = negamul(rhs, one_minus_z(e))
    if lhs == rhs:
        exact += 1
print("N(64) exact:", exact, flush=True)

# ---- J_15(64): trace law over 15-subsets of 32 fibers ----
Z = [cmath.exp(2j * math.pi * k / 32) for k in range(32)]
def half_e(hexp):
    n = len(hexp)
    E = np.zeros((1 << n, 8), dtype=complex)
    size = np.zeros(1 << n, dtype=np.int8)
    esum = np.zeros(1 << n, dtype=np.int16)
    E[0, 0] = 1.0
    for m in range(1, 1 << n):
        b = m & -m; i = b.bit_length() - 1; r = m ^ b
        y = Z[hexp[i]]
        E[m, 0] = 1.0
        E[m, 1:] = E[r, 1:] + y * E[r, :7]
        size[m] = size[r] + 1
        esum[m] = (esum[r] + hexp[i]) % 32
    g = {}
    for j in range(n + 1):
        sj = size == j
        for s_ in range(32):
            sel = sj & (esum == s_)
            if sel.any():
                g[(j, s_)] = (E[sel],
                              np.arange(1 << n)[sel])
    return g
HA, HB = list(range(0, 16)), list(range(16, 32))
gA = half_e(HA)
gB = half_e(HB)
print("half e-tables built", flush=True)
signs = np.array([(-1) ** j for j in range(8)], dtype=float)
count15 = 0
cand = []
for (j1, s1), (EA, mA) in gA.items():
    j2 = 15 - j1
    if j2 < 0 or j2 > 16: continue
    s2 = (16 - s1) % 32
    got = gB.get((j2, s2))
    if got is None: continue
    EB, mB = got
    U = EA * signs           # u~_j = (-1)^j e_j
    Vt = EB * signs
    W = np.cumsum(Vt, axis=1)        # prefix sums
    Wrev = W[:, ::-1]                # W_{7-j}
    T = -(U @ Wrev.T)                # T[a,b] = -(sum u~_j W_{7-j})
    mask = (np.abs(T.real + 3.0) < 1e-6)
    idx = np.argwhere(mask)
    for a, b in idx:
        cand.append((int(mA[a]), int(mB[b])))
    count15 += len(idx)
print("J_15(64) candidates (float):", count15, flush=True)
# exact verification of candidates in Z[zeta_32]
def e_vec_exact(exps):
    es = [[0]*HALF for _ in range(9)]
    es[0] = [1] + [0]*(HALF-1)
    for e in exps:
        z = zpow(e)
        for m in range(8, 0, -1):
            if any(es[m-1]):
                prod = negamul(es[m-1], z)
                es[m] = [a + b for a, b in zip(es[m], prod)]
    return es
ok15 = 0
for m1, m2 in cand:
    exps = [HA[t] for t in range(16) if (m1 >> t) & 1] + \
           [HB[t] for t in range(16) if (m2 >> t) & 1]
    es = e_vec_exact(exps)
    # S7 = sum_{m=1}^{7} (-1)^{m+1} e_m ; condition Re(S7) = -3:
    # Re in Z[zeta]: S7 + conj(S7) = -6
    S = [0]*HALF
    for m in range(1, 8):
        sgn = 1 if m % 2 == 1 else -1
        S = [a + sgn * b for a, b in zip(S, es[m])]
    conj = [0]*HALF
    conj[0] = S[0]
    for i in range(1, HALF):
        conj[HALF - i] -= S[i]
    tot = [a + b for a, b in zip(S, conj)]
    if tot == [-6] + [0]*(HALF-1):
        ok15 += 1
print("J_15(64) exact:", ok15, flush=True)
ok = (P64 == 9392085 and exact == len(hits1) == 26084
      and ok15 == 0 == count15)
print(f"[{'PASS' if ok else 'FAIL'}] rung 3: J_16 = {P64:,} + "
      f"{exact:,} = {P64 + exact:,}; J_15 = 0 (torsion die-out); "
      f"N/P = {exact / P64:.4f} (1.60 / 0.23 / 0.0028 across "
      f"rungs — the census bin dominates)")
print("ALL PASS" if ok else "1 FAILURES")
sys.exit(0 if ok else 1)
