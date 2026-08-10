"""Round 3 of the graded-rigidity campaign: the exact-minimal
difference graph (GRADED-RIGIDITY-2026-08-09.md, round-2 verdict).

THE OBJECT. Vertices = list members; edges join members whose
difference is a codeword of EXACTLY minimum weight d_min = s-k+1
(excess-0 in the round-2 anatomy). This is the ch. 1 clique
formulation refined: the cut-clique graph (L_q = max clique of the
syndrome cut) with edges GRADED by difference weight; the minimal
layer is the skeleton the B_mult classification describes.

ROUND-3 FINDING (first run): the orbit conjecture is REFUTED — no
index symmetry survives the spikes and the graph does NOT split
into small components. Instead it is nearly ONE GIANT COMPONENT
(2674 of 2678 at the record cell; all 18 at (16,7,9), 72 of 153
possible minimal edges). The list is a MINIMAL-WALK FAMILY: every
member reachable from any other by steps that are each a
classified minimal codeword — so the gate measures the walk
geometry: degrees, BFS depth from the deepest (pair-richest)
members, and the diameter. Small diameter = an explicit
parametrization of the whole list by (deep anchor) + (few
classified minimal steps): the dyadic own-core multiplicities are
pencil-parameter counts (a derived-side mechanism), not global
orbits.

The gate: builds the graph at (16,7,9) [18 members, both primes]
and (32,15,17) [the 2678-member record list]; computes components
and their size histogram against the round-1 dyadic
multiplicities; TESTS the candidate index symmetries (negation
i -> i + s/2, inversion i -> -i, dilation i -> i + 1, and the
group they generate) for list preservation and orbit-component
agreement; saves the graph data for the companion visualization
(scratchpad/diff_graph_*.npz).
"""

GATE = {
    "labels": ["eng:diffgraph"],
    "notes": "exact-minimal difference graph: components vs symmetry "
             "orbits; the clique formulation graded by weight",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_diff_graph.py",
}

import functools
import time
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []
SCRATCH = ("/private/tmp/claude-501/-Users-prashanth-Dev-Research"
           "-cryptography-proximity-explorations/08b1818a-1371-4d60"
           "-ac02-f5b50b93926b/scratchpad")


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def spiked_word(p, s, k):
    top = np.array([int(x) % p for x in vanish.top_word(p, s, k + 1, 0)],
                   dtype=np.int64)
    w = top.copy()
    w[0] = (w[0] - 4) % p
    w[s // 2] = (w[s // 2] + 4) % p
    return w


def pairwise_agreement(lst):
    """L x L agreement-count matrix, chunked."""
    L = lst.shape[0]
    A = np.empty((L, L), dtype=np.int32)
    step = max(1, (1 << 24) // (L * lst.shape[1]))
    for i0 in range(0, L, step):
        blk = lst[i0:i0 + step]
        A[i0:i0 + step] = (blk[:, None, :] == lst[None, :, :]).sum(axis=2)
    return A


def index_perms(s):
    """The candidate symmetries as index permutations of mu_s."""
    idx = np.arange(s)
    return {
        "negation": (idx + s // 2) % s,
        "inversion": (-idx) % s,
        "dilation": (idx + 1) % s,
    }


def analyze(p, s, k, name, w, lst):
    n = s // 2
    kod = (k - 1) // 2
    L = lst.shape[0]
    dmin = s - k + 1
    wv = np.asarray(w, dtype=np.int64)
    # class (pair count) per member, for coloring and the orbit story
    pair_ct = np.empty(L, dtype=np.int64)
    for i in range(L):
        ag = np.flatnonzero(lst[i] == wv)
        slots = Counter(int(x) % n for x in ag)
        pair_ct[i] = sum(1 for m in slots.values() if m == 2)
    A = pairwise_agreement(lst)
    excess = (s - A) - dmin                       # difference-weight excess
    np.fill_diagonal(excess, -1)
    ii, jj = np.nonzero(excess == 0)
    keep = ii < jj
    edges = np.stack([ii[keep], jj[keep]], axis=1)
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                   shape=(L, L))
    ncomp, comp = connected_components(g, directed=False)
    comp_sizes = Counter(np.bincount(comp).tolist())
    print(f"  {name}: L={L}, minimal edges {len(edges)}, components "
          f"{ncomp}, size histogram {dict(sorted(comp_sizes.items()))}")

    # walk geometry: degrees, BFS from the pair-richest members,
    # diameter of the giant component
    from scipy.sparse.csgraph import shortest_path
    deg = np.bincount(edges.ravel(), minlength=L)
    anchors = np.flatnonzero(pair_ct == pair_ct.max())
    gsym = g + g.T
    d_anchor = shortest_path(gsym, indices=anchors, unweighted=True)
    reach = np.isfinite(d_anchor).any(axis=0)
    depth = np.where(reach, np.nanmin(
        np.where(np.isfinite(d_anchor), d_anchor, np.nan), axis=0), -1)
    depth_hist = Counter(int(v) for v in depth[reach])
    giant = np.bincount(comp).argmax()
    in_giant = comp == giant
    ecc = shortest_path(gsym, indices=np.flatnonzero(in_giant)[:1],
                        unweighted=True)[0][in_giant]
    print(f"      degrees: min {deg.min()} med {int(np.median(deg))} "
          f"max {deg.max()};  BFS depth from pair-richest "
          f"(l={int(pair_ct.max())}) members: {dict(sorted(depth_hist.items()))} "
          f"(unreached: {int((~reach).sum())})")
    print(f"      giant-component eccentricity sample: max "
          f"{int(np.nanmax(ecc))}")

    # symmetry tests: which index actions preserve the member SET,
    # and do components refine orbits of the preserved group?
    key = {tuple(lst[i].tolist()): i for i in range(L)}
    perms = index_perms(s)
    preserved = {}
    for pname, perm in perms.items():
        mapped = lst[:, perm]
        img = [key.get(tuple(row.tolist()), -1) for row in mapped]
        if all(v >= 0 for v in img):
            preserved[pname] = np.array(img)
    print(f"      preserved symmetries: {sorted(preserved)}")
    # orbits of the preserved group (closure under all preserved maps)
    orbit = np.arange(L)

    def find(x):
        while orbit[x] != x:
            orbit[x] = orbit[orbit[x]]
            x = orbit[x]
        return x

    for img in preserved.values():
        for i in range(L):
            a, b = find(i), find(int(img[i]))
            if a != b:
                orbit[a] = b
    labels = np.array([find(i) for i in range(L)])
    orb_sizes = Counter(np.bincount(np.unique(labels,
                                              return_inverse=True)[1]
                                    ).tolist())
    n_orb = len(np.unique(labels))
    print(f"      symmetry orbits: {n_orb}, size histogram "
          f"{dict(sorted(orb_sizes.items()))}")
    # containment both ways
    comp_refines_orbit = all(
        len(set(labels[comp == c])) == 1 for c in range(ncomp))
    orbit_refines_comp = all(
        len(set(comp[labels == o])) == 1 for o in np.unique(labels))
    print(f"      components refine orbits: {comp_refines_orbit}; "
          f"orbits refine components: {orbit_refines_comp} "
          f"(REPORT — the orbit conjecture is refuted; the walk "
          f"geometry above is the structure)")
    np.savez(f"{SCRATCH}/diff_graph_{s}_{k}_{p}.npz",
             edges=edges, excess=excess, comp=comp, pair_ct=pair_ct,
             labels=labels, lst_agree_w=(lst == wv).sum(axis=1))
    return ncomp, comp_sizes, comp_refines_orbit


# --- (16,7,9), both primes
for p in (65537, 97):
    s, k, t = 16, 7, 9
    dom = [int(x) for x in vanish.subgroup(p, s)]
    w = spiked_word(p, s, k)
    lst = np.asarray(vanish.list_decode(p, dom, k,
                                        [int(v) for v in w], t),
                     dtype=np.int64)
    print(f"\n=== (16,7,9), p = {p} ===")
    ncomp, sizes, _ = analyze(p, s, k, f"spiked t={t}", w, lst)
    check(f"(16,7,9)@{p}: single giant minimal-walk component",
          ncomp == 1)

# --- (32,15,17), the record list
p, s, k = 65537, 32, 15
w = spiked_word(p, s, k)
raw = np.load(f"{SCRATCH}/record_list.npy").astype(np.int64)
print(f"\n=== (32,15,17), p = {p}: record list ===")
ncomp, sizes, _ = analyze(p, s, k, "spiked t=17", w, raw)
check("(32,15,17): giant minimal-walk component >= 2674 members",
      max(sizes) >= 2674)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
