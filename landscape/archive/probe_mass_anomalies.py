"""Probe: dissection of the level-32 mass anomalies of the
unit-equation solution census (follow-up to probe_lattice_box:
masses 6, 16, 32, 64 vs the naive silenced-cube bound 8).

For each configuration (skeleton = pairs P, halves H, special-16
flag), the solutions sharing it differ only in side vectors
x in {0,1}^H. This probe measures, per mass class:
  - h = |H|, density mass/2^h;
  - skeleton features: #complementary slot-pairs {e, 16-e} in H
    (each carries the relation u_e u_{16-e} = -1), torsion slot
    8 in H (u_8 = zeta^8), pairs count, special flag;
  - side-set geometry: affine subspace of F_2^h? dimension;
    parity split (solutions per sum-parity class);
and prints one grouped table per mass class for law-hunting.
"""
import sys
from collections import Counter, defaultdict

sys.path.insert(0, '../..')
import vanish  # noqa: E402

P = 2130706433


def solutions_32():
    dom = vanish.subgroup(P, 32)
    out = []
    for c in range(32):
        tgt = 8 * (1 + dom[c]) % P
        out.extend(vanish.valuemap_fiber_members(
            P, 32, list(range(1, 16)), list(range(16, 32)),
            16, c, 1, tgt, 10**6))
    return out


def skeleton(E):
    s = set(E)
    pairs, halves, sides = [], [], []
    for e in range(1, 16):
        lo, hi = e in s, (e + 16) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
            sides.append(int(hi))
    return tuple(pairs), tuple(halves), tuple(sides), int(16 in s)


def is_affine(vecs):
    if not vecs:
        return False, -1
    base = vecs[0]
    diffs = {v ^ base for v in vecs}
    for a in diffs:
        for b in diffs:
            if a ^ b not in diffs:
                return False, -1
    import math
    return True, int(math.log2(len(diffs))) if len(diffs) else 0


def main():
    sols = solutions_32()
    assert len(sols) == 26084
    groups = defaultdict(list)
    for E in sols:
        p_, h_, x_, sp = skeleton(E)
        groups[(p_, h_, sp)].append(x_)

    by_mass = defaultdict(list)
    for key, xs in groups.items():
        by_mass[len(xs)].append((key, xs))

    for mass in sorted(by_mass, reverse=True):
        entries = by_mass[mass]
        rows = Counter()
        examples = []
        for (p_, h_, sp), xs in entries:
            h = len(h_)
            comp = sum(1 for e in h_ if e < 8 and (16 - e) in h_)
            tors = int(8 in h_)
            vecs = [int(''.join(map(str, x)), 2) for x in xs]
            aff, dim = is_affine(vecs)
            par = Counter(bin(v).count('1') % 2 for v in vecs)
            rows[(h, comp, tors, sp, len(p_), aff, dim,
                  tuple(sorted(par.values())))] += 1
            if len(examples) < 2:
                examples.append((p_, h_, sp, sorted(vecs)))
        print(f"== mass {mass}  ({len(entries)} configs)")
        for (h, comp, tors, sp, np_, aff, dim, par), cnt in \
                sorted(rows.items()):
            print(f"   x{cnt:<5} h={h} comp_pairs={comp} "
                  f"torsion8={tors} special16={sp} pairs={np_} "
                  f"affine={aff} dim={dim} parity_split={par}")
        if mass >= 6:
            for p_, h_, sp, vecs in examples:
                print(f"   e.g. pairs={p_} halves={h_} sp={sp} "
                      f"sides={[format(v, 'b').zfill(len(h_)) for v in vecs][:8]}"
                      f"{'...' if len(vecs) > 8 else ''}")


if __name__ == "__main__":
    main()
