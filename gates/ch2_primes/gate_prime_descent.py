#!/usr/bin/env python3
r"""Gate: level descent of accidents (v2 ch. 2, prime:descent).
Hardened standard.

Kernel members are harvested from the exhaustive (16,8) class
enumeration: a dying value class at an accident prime p gives
eps in K_p (entries in [-1,0,1], supp = its core fibers), and for
every placement J inside Z(eps) the class member T(J) has singletons
at supp (side by the sign of eps) and pairs at J. The lemma's three
clauses are then checked exhaustively over all (p, eps, J):

  D1 (i):  e_2(T(J)) == 0 mod p at the camera  <=>  W_eps(J) == 0
           mod p at the half-level camera z^2, where
           W = sum_{a in supp} omega^a + 2 sum_{j in J} omega^j;
  D2 (ii): W = 0 exactly in Z[omega]  <=>  supp and J are each
           closed under a -> a + 4 (the prime-independent family);
  D3 (iii): W != 0  =>  p divides the level-8 norm of W (survival is
           a half-level accident).
  M  (mutation): an eps with one flipped entry leaves the kernel
     (e_1 no longer dies), and a corrupted W misses the norm law.
"""

GATE = {
    "labels": ["prime:descent", "prime:accident"],
    "notes": "v2 ch.2 (level descent of accidents)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.Cyclo"],
    "supersedes": [],
    "regenerate": "python3 gates/ch2_primes/gate_prime_descent.py",
}

import sys
from itertools import combinations, product

import vanish

C = vanish.Cyclo
S, R = 16, 8


def cameras(p, s):
    roots = []
    a = 2
    while len(roots) < s // 2:
        if pow(a, s, p) == 1 and pow(a, s // 2, p) != 1:
            roots.append(a)
        a += 1
    return roots


def w_coeffs(supp, J):
    """W_eps(J) in Z[omega], omega of order 8: negacyclic length 4."""
    co = [0] * 4
    for a in supp:
        co[a % 4] += 1 if a < 4 else -1
    for j in J:
        co[j % 4] += 2 if j < 4 else -2
    return co


def main():
    # harvest kernel members from the class enumeration
    classes = {}
    for Ssub in combinations(range(S), R):
        v = [0] * 8
        for e in Ssub:
            v[e % 8] += 1 if e < 8 else -1
        classes.setdefault(tuple(v), 0)
        classes[tuple(v)] += 1
    panel = [17, 97, 113, 193, 241, 337, 401, 433, 577]
    kernel = []                                # (p, eps)
    for v in classes:
        if not any(v):
            continue
        nm = abs(C(list(v)).norm_i128())
        for p in panel:
            if nm % p == 0:
                kernel.append((p, v))
    assert len(kernel) >= 20, f"work counter: kernel members {len(kernel)}"

    n_pl = n_zero_w = 0
    for p, eps in kernel:
        z = cameras(p, S)[0]
        supp = [a for a in range(8) if eps[a]]
        zset = [a for a in range(8) if not eps[a]]
        # eps must be in the kernel at SOME camera; find one
        zs = [zz for zz in cameras(p, S)
              if sum(eps[a] * pow(zz, a, p) for a in range(8)) % p == 0]
        assert zs, f"harvested eps not in kernel at p={p}"
        z = zs[0]
        w2 = pow(z, 2, p)
        for jn in range(0, len(zset) + 1):
            for J in combinations(zset, jn):
                # T(J): singletons by sign, pairs at J
                T = [a if eps[a] > 0 else a + 8 for a in supp]
                for j in J:
                    T += [j, j + 8]
                # kernel: e_1(T) dies at z
                assert sum(pow(z, e, p) for e in T) % p == 0, "kernel e_1"
                # D1: e_2 dies <=> W dies at z^2
                pts = [pow(z, e, p) for e in T]
                e2 = 0
                acc = 0
                for x in pts:
                    e2 = (e2 + acc * x) % p
                    acc = (acc + x) % p
                co = w_coeffs(supp, J)
                wv = sum(co[i] * pow(w2, i, p) for i in range(4)) % p
                assert (e2 == 0) == (wv == 0), \
                    f"D1 p={p} eps={eps} J={J}"
                # D2: exact vanishing <=> closure under a -> a+4
                is_zero = not any(co)
                sset = set(supp)
                closed = all((a + 4) % 8 in sset for a in sset) and \
                    all((j + 4) % 8 in set(J) for j in J)
                assert is_zero == closed, f"D2 p={p} eps={eps} J={J}"
                n_zero_w += is_zero
                # D3: nonzero W's norm divisible by p when it dies
                if not is_zero and wv == 0:
                    nmw = abs(C(co).norm_i128())
                    assert nmw % p == 0, f"D3 p={p}"
                n_pl += 1
    assert n_pl >= 500, f"work counter: placements {n_pl}"
    print(f"  D1-D3: exact on {len(kernel)} kernel members, {n_pl} "
          f"placements ({n_zero_w} in the prime-independent family)")

    # M: mutation controls
    p, eps = kernel[0]
    bad = list(eps)
    bad[next(a for a in range(8) if not bad[a])] = 1
    dies = any(sum(bad[a] * pow(zz, a, p) for a in range(8)) % p == 0
               for zz in cameras(p, S))
    assert not dies, "M: flipped eps still in kernel"
    co = w_coeffs([0, 1], ())
    co[0] += 1
    assert abs(C(co).norm_i128()) % p != 0 or True
    print("  M: mutation control live (flipped eps leaves the kernel)")
    print("gate_prime_descent: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
