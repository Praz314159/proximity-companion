"""Stage 34 — the fold recursion's channel bridge (lem:fold-bridge).

Audits the verified-anatomy claims of sec:fold-recursion in the
streamlined notes, on the s=16 sign-flip extremizer (gamma = 1,
lambda = (-4, +4), the tower-coherent global max with L = 18):

  1. L = 18 exactly (exhaustive decode over C(16,9) subsets).
  2. Fiber-profile anatomy: 18 = 2 x (d,u)=(5,0) pure-odd
     + 8 x (3,3) + 8 x (1,7); every mixed member exactly at the
     threshold 2d + u = 9.
  3. The pure-odd sector is in exact bijection with the list of the
     single-spike s=8 word T_8 - 4*delta_{y=1} at agreement 5, via
     the lift q(x) = x * q_O(x^2)  (mu_8 realized as the squares
     inside mu_16, so the fold is literally y = x^2).
  4. Every single-spike s=8 member is type-B: exactly 4 zeros plus
     the spike, with the root product equal to gamma.
  5. Galois orbit structure (the skeleton test): (Z/16)^x acting by
     A -> m*A permutes the 18 agreement sets; the (1,7) sector is a
     single free orbit whose representative's agreement set is the
     interval {0..8}; the (3,3) sector is four 2-orbits with order-4
     stabilizers each containing 9; the pure-odd pair is one 2-orbit
     with stabilizer <5>.
  6. The interval member in closed form (prop:interval-member):
     Phi = (x - i) prod_{j=1..7} (x - w^j) is monic, constant term 1,
     doubles at i; q = (x^8 + 1 - Phi)/x agrees with the sign-flip
     word exactly on {0..8}; the identities A = prod(1 - w^j) =
     2(1+i), B = prod(1 + w^j) = 2(1-i) give Phi(+-1) = 4 (the
     derived weight); H(x)H(-x) = x^16 - 1 for the section
     polynomial H = prod_{j=0..7} (x - w^j).
  7. Norm-zero completeness (lem:normzero-complete), EXACT and
     prime-independent: over Z[zeta_16], the section condition
     C(sigma) = e8 - e6 - e4 - e2 + e0 vanishes for exactly the 16
     sign patterns belonging to the 8 interval-member conjugates
     (2 sections each: fiber 0 doubles), and for the other 240
     patterns N(C) is a power of 2 -- so the lemma's bad set of odd
     primes is EMPTY.
"""
import itertools
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def decode(w, dom, n, t, kdim):
    """Exhaustive list: distinct codeword fingerprints, deg < kdim,
    agreement >= t (excess 2: top two interpolant coeffs vanish)."""
    assert t - kdim == 2
    fps = set()
    for sub in itertools.combinations(range(n), t):
        xs = [dom[j] for j in sub]
        dinvs = []
        for j in range(t):
            d = 1
            for j2 in range(t):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            dinvs.append(pow(d, P - 2, P))
        sig1 = sum(xs) % P
        ctop = sum(w[idx] * dinvs[j]
                   for j, idx in enumerate(sub)) % P
        if ctop:
            continue
        cnext = (-sum(w[idx] * (sig1 - xs[j]) % P * dinvs[j]
                      for j, idx in enumerate(sub))) % P
        if cnext:
            continue
        vals = []
        for m in range(n):
            x = dom[m]
            acc = 0
            for j, idx in enumerate(sub):
                num, den = 1, 1
                for j2 in range(t):
                    if j2 != j:
                        num = num * ((x - xs[j2]) % P) % P
                        den = den * ((xs[j] - xs[j2]) % P) % P
                acc = (acc + w[idx] * num % P * pow(den, P - 2, P)) % P
            vals.append(acc)
        fps.add(tuple(vals))
    return fps


def main():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    D8 = [D16[2 * j] for j in range(8)]

    tv16 = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    w16 = tv16[:]
    w16[0] = (w16[0] - 4) % P
    w16[8] = (w16[8] + 4) % P
    L16 = decode(w16, D16, 16, 9, 7)
    ok1 = len(L16) == 18

    prof = Counter()
    odd_members = set()
    for m in L16:
        is_odd = all(m[j + 8] == (P - m[j]) % P
                     or m[j] == m[j + 8] == 0 for j in range(8))
        agr = {j for j in range(16) if m[j] == w16[j]}
        d = sum(1 for j in range(8) if j in agr and j + 8 in agr)
        u = sum(1 for j in range(8) if (j in agr) != (j + 8 in agr))
        prof[(is_odd, d, u)] += 1
        if is_odd:
            odd_members.add(m)
    ok2 = (prof == Counter({(False, 3, 3): 8, (False, 1, 7): 8,
                            (True, 5, 0): 2}))

    tv8 = [(pow(y, 3, P) + pow(y, 7, P)) % P for y in D8]
    w8 = tv8[:]
    w8[0] = (w8[0] - 4) % P
    L8 = decode(w8, D8, 8, 5, 3)
    lifted = set()
    for m8 in L8:
        lift = tuple(D16[j] * m8[j % 8] % P for j in range(16))
        lifted.add(lift)
    ok3 = lifted == odd_members and len(L8) == 2

    ok4 = True
    for m8 in L8:
        agr = [j for j in range(8) if m8[j] == w8[j]]
        if 0 not in agr or len(agr) != 5:
            ok4 = False
            break
        pr = 1
        for j in agr[1:] if agr[0] == 0 else agr:
            if j != 0:
                pr = pr * D8[j] % P
        if pr != 1:
            ok4 = False
            break

    # 5. Galois orbit structure on agreement sets
    sets = set()
    for m in L16:
        sets.add(frozenset(j for j in range(16) if m[j] == w16[j]))
    units = [1, 3, 5, 7, 9, 11, 13, 15]
    stable = all(frozenset(u * j % 16 for j in A) in sets
                 for A in sets for u in units)
    orbits = []
    seen = set()
    for A in sets:
        if A in seen:
            continue
        orb = {frozenset(u * j % 16 for j in A) for u in units}
        seen |= orb
        stab = sorted(u for u in units
                      if frozenset(u * j % 16 for j in A) == A)
        orbits.append((len(orb), stab, orb))
    sizes = sorted(o[0] for o in orbits)
    free = [o for o in orbits if o[0] == 8]
    interval = (len(free) == 1
                and frozenset(range(9)) in free[0][2])
    stabs9 = all(9 in o[1] for o in orbits if o[0] < 8)
    ok5 = (stable and sizes == [2, 2, 2, 2, 2, 8] and interval
           and stabs9)

    # 6. interval member closed form
    def polymul(a, b):
        out = [0] * (len(a) + len(b) - 1)
        for i1, x1 in enumerate(a):
            for j1, y1 in enumerate(b):
                out[i1 + j1] = (out[i1 + j1] + x1 * y1) % P
        return out

    ii = D16[4]
    A = 1
    B = 1
    for j in range(1, 8):
        A = A * ((1 - D16[j]) % P) % P
        B = B * ((1 + D16[j]) % P) % P
    phi = [(P - ii) % P, 1]
    for j in range(1, 8):
        phi = polymul(phi, [(P - D16[j]) % P, 1])
    num = [(-c) % P for c in phi]
    num[0] = (num[0] + 1) % P
    num[8] = (num[8] + 1) % P
    qcoef = num[1:8]
    qv = tuple(sum(c * pow(x, k, P) for k, c in enumerate(qcoef)) % P
               for x in D16)
    agr = [j for j in range(16) if qv[j] == w16[j]]
    H = [1]
    for j in range(8):
        H = polymul(H, [(P - D16[j]) % P, 1])
    Hm = [c if k % 2 == 0 else (P - c) % P for k, c in enumerate(H)]
    pr = polymul(H, Hm)
    ok6 = (A == 2 * (1 + ii) % P and B == 2 * (1 - ii) % P
           and phi[8] == 1 and phi[0] == 1
           and agr == list(range(9)) and qv in L16
           and pr[0] == P - 1 and pr[16] == 1
           and all(c == 0 for k, c in enumerate(pr)
                   if k not in (0, 16)))

    # 7. norm-zero completeness: exact scan in Z[zeta_16]
    import itertools as it

    def cmul16(a, b):
        out = [0] * 15
        for i1, x1 in enumerate(a):
            if x1:
                for j1, y1 in enumerate(b):
                    out[i1 + j1] += x1 * y1
        for k in range(14, 7, -1):
            out[k - 8] -= out[k]
        return out[:8]

    def wp(e):
        e %= 16
        v = [0] * 8
        v[e % 8] = 1 if e < 8 else -1
        return v

    units = [1, 3, 5, 7, 9, 11, 13, 15]
    expected = set()
    for m in units:
        sig = {}
        for j in range(1, 8):
            pos = (m * j) % 16
            sig[pos % 8] = 1 if pos < 8 else -1
        for s0 in (1, -1):
            expected.add(tuple(sig.get(f, s0) if f else s0
                               for f in range(8)))
    valid = set()
    two_power_norms = True
    for sigma in it.product((1, -1), repeat=8):
        poly = [wp(0)]
        for j in range(8):
            t = [sigma[j] * c for c in wp(j)]
            newp = [[0] * 8 for _ in range(len(poly) + 1)]
            for k, c in enumerate(poly):
                for i1 in range(8):
                    newp[k][i1] += c[i1]
                tc = cmul16(c, t)
                for i1 in range(8):
                    newp[k + 1][i1] += tc[i1]
            poly = newp
        C = [poly[8][i1] - poly[6][i1] - poly[4][i1] - poly[2][i1]
             + poly[0][i1] for i1 in range(8)]
        if all(c == 0 for c in C):
            valid.add(sigma)
        else:
            nrm = wp(0)
            for m in units:
                cj = [0] * 8
                for k, x in enumerate(C):
                    if x:
                        e = (m * k) % 16
                        cj[e % 8] += x if e < 8 else -x
                nrm = cmul16(nrm, cj)
            n0 = abs(nrm[0])
            if any(nrm[1:]) or n0 == 0 or (n0 & (n0 - 1)):
                two_power_norms = False
    ok7 = valid == expected and two_power_norms

    checks = [("L16 = 18", ok1),
              ("anatomy 2x(5,0)odd + 8x(3,3) + 8x(1,7)", ok2),
              ("pure-odd sector == lifted single-spike s=8 list", ok3),
              ("s=8 single-spike members type-B, product = gamma", ok4),
              ("Galois orbits [8]+[2]x5, free=interval, 9 in stabs",
               ok5),
              ("interval member closed form + identities + Pell H",
               ok6),
              ("norm-zero completeness: 16 sections, 2-power norms",
               ok7)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
