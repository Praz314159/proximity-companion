"""Exploration round 2: (1) sigma-sector split (the deficit
identity predicts sigma = 1 dominates); (2) the torus profile of
|S(theta)|^2 at 32 (bulk level, concentration near rational
points, organization by depth); (3) the mu4 mechanism: D-power
torsion pins t'_j (D = 4 at L = 32) and the vanishing of
sum(Delta n * t') mod 2L on same-address pairs."""
import cmath
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law
from probe_membership import all_skeletons, budget_parities, target_atoms

L = 32
k = L // 4 - 1
P1 = 2_130_706_433

# ---------- (1) sigma sector ----------
def sigma_split():
    tot = Counter()
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        for _ in budget_parities(L, *sk):
            tot[sp] += 1
    n0, n1 = tot[0], tot[1]
    print(f"(1) sigma split of budget pairs at 32: sigma=0: {n0}, "
          f"sigma=1: {n1}  (P[sigma=1] = {n1/(n0+n1):.4f})")

# ---------- shared: enumerate with n-vectors ----------
def enumerate_pairs():
    al = alpha_law(L)
    a4 = {j: [int(4 * x) for x in al[j]] for j in range(1, L)}
    by_addr = defaultdict(list)   # m4 tuple -> list of n-dicts (cap 3)
    addr_count = Counter()
    for sk in all_skeletons(L):
        for pi, eps, t2 in budget_parities(L, *sk):
            n = target_atoms(L, *sk, t2)
            m4 = [0] * k
            for j, cnt in n.items():
                if cnt:
                    row = a4[j % L]
                    for c in range(k):
                        m4[c] += cnt * row[c]
            key = tuple(m4)
            addr_count[key] += 1
            if len(by_addr[key]) < 3:
                by_addr[key].append(dict(n))
    return by_addr, addr_count

# ---------- (2) torus profile ----------
def torus_profile(addr_count):
    keys = np.array(list(addr_count.keys()), dtype=np.float64)
    cnts = np.array(list(addr_count.values()), dtype=np.float64)
    total = cnts.sum()
    rng = np.random.default_rng(3)
    def S2(thetas):
        out = []
        for th in thetas:
            ph = keys @ th
            s = (cnts * np.exp(2j * np.pi * ph)).sum()
            out.append(abs(s) ** 2)
        return np.array(out)
    # bulk: uniform random theta
    bulk = S2(rng.random((300, k)))
    # near the depth-1 rational points (half-integer frequencies)
    half_pts = rng.integers(0, 2, size=(100, k)) / 2.0
    eps = rng.normal(0, 0.01, size=(100, k))
    near = S2(half_pts + eps)
    at_rat = S2(half_pts)
    print(f"(2) torus profile (|S|^2 / total^2):")
    print(f"    bulk (uniform theta): mean {bulk.mean()/total**2:.2e} "
          f"max {bulk.max()/total**2:.2e}")
    print(f"    at half-integer points: mean {at_rat.mean()/total**2:.2e}")
    print(f"    near (sd 0.01): mean {near.mean()/total**2:.2e}")
    print(f"    S2_addr/total^2 (Parseval mass) = "
          f"{203282616/total**2:.2e}; #classes {len(cnts)}")

# ---------- (3) mu4 mechanism ----------
def mu4_pins(by_addr):
    # camera with order-2L root
    p = P1
    g = 2
    while not all(pow(g, (p - 1) // q, p) != 1 for q in (2, 127)):
        g += 1
    w2 = pow(g, (p - 1) // (2 * L), p)     # order 64
    z = w2 * w2 % p                        # order 32
    dlog = {}
    w = 1
    for t in range(2 * L):
        dlog[w] = t
        w = w * w2 % p
    al = alpha_law(L)
    a4 = {j: [int(4 * x) for x in al[j]] for j in range(1, L)}
    onem = [(1 - pow(z, e, p)) % p for e in range(L)]
    inv = lambda x: pow(x, p - 2, p)
    u = [None] + [(1 + pow(z, c, p)) * inv(onem[c]) % p
                  for c in range(1, k + 1)]
    tpin = {}
    for j in range(1, L):
        vj = math.gcd(j, L)
        x = pow(onem[j], 4, p) * inv(pow(onem[1], 4 * vj, p)) % p
        for c in range(k):
            a = a4[j][c]
            f = inv(u[c + 1]) if a > 0 else u[c + 1]
            x = x * pow(f, abs(a), p) % p
        tpin[j] = dlog[x]
    # relation test: same-address pairs
    bad = tested = 0
    tau_seen = Counter()
    for key, nlist in by_addr.items():
        if len(nlist) < 2:
            continue
        base = nlist[0]
        for other in nlist[1:]:
            dt = 0
            js = set(base) | set(other)
            for j in js:
                dn = base.get(j, 0) - other.get(j, 0)
                dt += dn * tpin[j % L]
            tested += 1
            if dt % (2 * L) != 0:
                bad += 1
            tau_seen[dt % (2 * L)] += 1
    print(f"(3) mu4 mechanism: same-address combos tested {tested}, "
          f"sum(Dn * t'_4) != 0 mod 2L: {bad}")
    print(f"    Dt' residues seen: {dict(tau_seen)}")

def main():
    sigma_split()
    by_addr, addr_count = enumerate_pairs()
    torus_profile(addr_count)
    mu4_pins(by_addr)

if __name__ == "__main__":
    main()
