"""Round 2 of the graded-rigidity campaign: the perturbation-transfer
lemma, gated, and the representation-view anatomy
(GRADED-RIGIDITY-2026-08-09.md sec. 2a-2b).

LEMMA (perturbation transfer; proven in the note). If w and b
differ exactly on Sigma (|Sigma| = sigma, meeting sigma' slots),
then for every codeword f: agr(f, w) <= agr(f, b) + sigma, and
|pairs_w(f) - pairs_b(f)| <= sigma'. Hence Lam_t(w) subset
Lam_{t-sigma}(b), surplus caps shift by at most sigma, strata by
at most sigma'.

The gate verifies both clauses member-by-member on decoded lists
(spiked/flip vs the top base word, sigma = 2, sigma' = 1) at
(16,7) both primes and on the cached (32,15) record list, checks
the cap-formula instance a_max(spiked) <= a_max(top) + 2 with the
equality witnesses, and measures the REPRESENTATION-VIEW anatomy:
pairwise agreement of pair-deficient members (difference weight =
s - agr vs the minimum distance s - k + 1 — near-minimality), and
the slot structure of the differences (the objects the B_mult
classification describes).
"""

GATE = {
    "labels": ["eng:transferlemma"],
    "notes": "perturbation-transfer lemma verified member-by-member; "
             "pair-deficient differences measured against the "
             "near-minimal-codeword classification",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_surplus_transfer.py",
}

import functools
import time
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def words(p, s, k):
    top = np.array([int(x) % p for x in vanish.top_word(p, s, k + 1, 0)],
                   dtype=np.int64)
    flip = top.copy()
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = top.copy()
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    return top, flip, spiked


def classify(lst, wv, n):
    """(agreement, pair-count) per member against word values wv."""
    out = []
    for i in range(lst.shape[0]):
        ag = np.flatnonzero(lst[i] == wv)
        slots = Counter(int(x) % n for x in ag)
        out.append((len(ag), sum(1 for m in slots.values() if m == 2)))
    return out


def transfer_leg(p, s, k, name, w, top, lst):
    """Verify lemma clauses (i)-(ii) member-by-member (sigma = 2,
    sigma' = 1 for the spiked/flip perturbations of top)."""
    n = s // 2
    wv = np.asarray(w, dtype=np.int64)
    tv = np.asarray(top, dtype=np.int64)
    ok_i = ok_ii = True
    for i in range(lst.shape[0]):
        aw = int((lst[i] == wv).sum())
        ab = int((lst[i] == tv).sum())
        ok_i &= aw <= ab + 2
        slots_w = Counter(int(x) % n
                          for x in np.flatnonzero(lst[i] == wv))
        slots_b = Counter(int(x) % n
                          for x in np.flatnonzero(lst[i] == tv))
        pw = sum(1 for m in slots_w.values() if m == 2)
        pb = sum(1 for m in slots_b.values() if m == 2)
        ok_ii &= abs(pw - pb) <= 1
    check(f"{name}: (i) agr(f,w) <= agr(f,top)+2 for all "
          f"{lst.shape[0]} members", ok_i)
    check(f"{name}: (ii) |pairs_w - pairs_top| <= 1 for all members",
          ok_ii)


def anatomy(p, s, k, name, w, lst, t):
    """Representation-view anatomy of the pair-deficient members:
    pairwise agreement (difference weight = s - agr), nearness to
    the minimum distance, and difference slot structure."""
    n = s // 2
    kod = (k - 1) // 2
    wv = np.asarray(w, dtype=np.int64)
    defi = []
    for i in range(lst.shape[0]):
        ag = np.flatnonzero(lst[i] == wv)
        slots = Counter(int(x) % n for x in ag)
        if sum(1 for m in slots.values() if m == 2) < kod:
            defi.append(i)
    if len(defi) < 2:
        print(f"  {name} t={t}: <2 pair-deficient members — no anatomy")
        return
    agr_hist, dw_hist, dslot_pairs = Counter(), Counter(), Counter()
    dmin = s - k + 1
    for i, j in combinations(defi, 2):
        agr = int((lst[i] == lst[j]).sum())
        agr_hist[agr] += 1
        diff_w = s - agr
        dw_hist[diff_w - dmin] += 1          # excess over minimum
        supp = np.flatnonzero(lst[i] != lst[j])
        sl = Counter(int(x) % n for x in supp)
        dslot_pairs[sum(1 for m in sl.values() if m == 2)] += 1
    print(f"  {name} t={t}: {len(defi)} pair-deficient members, "
          f"{len(agr_hist)} distinct pairwise agreements")
    print(f"      pairwise agr histogram {dict(sorted(agr_hist.items()))}")
    print(f"      difference weight EXCESS over d_min={dmin}: "
          f"{dict(sorted(dw_hist.items()))}")
    print(f"      difference-support full-slot pairs: "
          f"{dict(sorted(dslot_pairs.items()))}")


# --- (16,7): decode legs, both primes
for p in (65537, 97):
    s, k = 16, 7
    dom = [int(x) for x in vanish.subgroup(p, s)]
    top, flip, spiked = words(p, s, k)
    print(f"\n=== (16,7), p = {p} ===")
    # cap-formula instance: a_max(top) then a_max(spiked/flip)
    caps = {}
    for name, w in [("top", top), ("flip", flip), ("spiked", spiked)]:
        cap = 0
        for t in range(k + 1, s + 1):
            lst = np.asarray(vanish.list_decode(p, dom, k,
                                                [int(v) for v in w], t),
                             dtype=np.int64)
            if lst.size:
                cap = t - k
        caps[name] = cap
    check(f"cap formula: a_max(flip) = {caps['flip']} <= "
          f"a_max(top) + 2 = {caps['top'] + 2} (equality: "
          f"{caps['flip'] == caps['top'] + 2})",
          caps["flip"] <= caps["top"] + 2)
    for name, w in [("flip", flip), ("spiked", spiked)]:
        for t in (8, 9):
            lst = np.asarray(vanish.list_decode(p, dom, k,
                                                [int(v) for v in w], t),
                             dtype=np.int64)
            if lst.size == 0:
                continue
            transfer_leg(p, s, k, f"{name} t={t}", w, top, lst)
            anatomy(p, s, k, name, w, lst, t)

# --- (32,15): the cached record list
p, s, k = 65537, 32, 15
top, flip, spiked = words(p, s, k)
raw = np.load("/private/tmp/claude-501/-Users-prashanth-Dev-Research"
              "-cryptography-proximity-explorations/08b1818a-1371-"
              "4d60-ac02-f5b50b93926b/scratchpad/record_list.npy"
              ).astype(np.int64)
print(f"\n=== (32,15), p = {p}: cached record list t=17 ===")
transfer_leg(p, s, k, "spiked t=17", spiked, top, raw)
anatomy(p, s, k, "spiked", spiked, raw, 17)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
