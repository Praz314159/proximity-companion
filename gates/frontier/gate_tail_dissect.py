"""Round 1 of the graded-rigidity campaign: the die-off dissection
(GRADED-RIGIDITY-2026-08-09.md sec. 5).

The census found extremal-family classes populated at graded surplus
a <= 3 and empty at a >= 4, every cell, every stratum. This gate
measures the mechanism on decodable cells: class-by-surplus
profiles (where each pair-count class empties), and the anatomy of
the last populated surplus — pair counts, spike alignment of the
agreement sets, own-core multiplicities, and the members' identity
against the unspiked top word (if every survivor is a classified
tier-law member, the die-off IS the family's tier structure, and
the tail statement reduces on the extremal locus to proven family
facts, isolating the funnel step as the remaining content).

Legs: (16,7) t = 8..12 (a = 1..5), both primes, battery, decoded
fresh; (32,15) t = 17 (a = 2) from the validated cached record
list. Surplus is a = t - k throughout (the witness identity).
"""

GATE = {
    "labels": ["eng:taildissect"],
    "notes": "die-off mechanism of pair-deficient classes at the "
             "surplus cap; member anatomy vs the classified family",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": ["graded-dbcensus"],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_tail_dissect.py",
}

import functools
import time
from collections import Counter, defaultdict
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()


def battery(p, s, k):
    t = k + 1
    top = np.array([int(x) % p for x in vanish.top_word(p, s, t, 0)],
                   dtype=np.int64)
    flip = top.copy()
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = top.copy()
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    return top, [("flip", flip), ("spiked", spiked)]


def dissect(p, s, k, name, w, top, t, lst):
    """Class profile + pair-deficient member anatomy for one list."""
    n = s // 2
    kod = (k - 1) // 2
    wv = np.asarray(w, dtype=np.int64)
    topv = np.asarray(top, dtype=np.int64)
    classes = defaultdict(list)
    for i in range(lst.shape[0]):
        ag = np.flatnonzero(lst[i] == wv)
        slots = Counter(int(x) % n for x in ag)
        Y = tuple(sorted(c for c, m in slots.items() if m == 2))
        classes[Y].append(i)
    prof = Counter(len(Y) for Y in classes for _ in classes[Y])
    own = Counter(len(Y) for Y in classes)
    a = t - k
    print(f"  {name} t={t} (a={a}): L={lst.shape[0]}  members by l "
          f"{dict(sorted(prof.items()))}  own cores {dict(sorted(own.items()))}")
    # anatomy of the pair-deficient members (l < kod)
    spike_slots = {0, n // 1 - n}  # slot 0 hosts positions 0 and s/2
    n_def = n_spike = 0
    top_agree = Counter()
    mult = Counter()
    for Y, members in classes.items():
        if len(Y) >= kod:
            continue
        mult[len(members)] += 1
        for i in members:
            n_def += 1
            ag = set(np.flatnonzero(lst[i] == wv).tolist())
            # the spike pair lives at positions 0 and s/2 — both in
            # slot 0; alignment = the agreement set meets slot 0
            if 0 in ag or s // 2 in ag:
                n_spike += 1
            top_agree[int((lst[i] == topv).sum())] += 1
    if n_def:
        print(f"      pair-deficient members {n_def}: spike-slot-touching "
              f"{n_spike}/{n_def}; agreement-with-TOP histogram "
              f"{dict(sorted(top_agree.items()))}; members-per-own-core "
              f"{dict(sorted(mult.items()))}")


# --- (16,7): decoded sweep across the die-off
for p in (65537, 97):
    s, k = 16, 7
    dom = [int(x) for x in vanish.subgroup(p, s)]
    top, words = battery(p, s, k)
    print(f"\n=== (16,7), p = {p}: t = 8..12 (a = 1..5) ===")
    for name, w in words:
        for t in range(8, 13):
            lst = np.asarray(vanish.list_decode(p, dom, k,
                                                [int(v) for v in w], t),
                             dtype=np.int64)
            if lst.size == 0:
                print(f"  {name} t={t} (a={t-k}): L=0  — class die-off")
                continue
            dissect(p, s, k, name, w, top, t, lst)

# --- (32,15): the cached record list at t = 17 (a = 2)
p, s, k = 65537, 32, 15
dom = [int(x) for x in vanish.subgroup(p, s)]
top, words = battery(p, s, k)
spiked = dict(words)["spiked"]
raw = np.load("/private/tmp/claude-501/-Users-prashanth-Dev-Research"
              "-cryptography-proximity-explorations/08b1818a-1371-"
              "4d60-ac02-f5b50b93926b/scratchpad/record_list.npy"
              ).astype(np.int64)
print(f"\n=== (32,15), p = {p}: cached record list, t = 17 (a = 2) ===")
dissect(p, s, k, "spiked", spiked, top, 17, raw)

print(f"\ndone ({time.time() - t0:.0f}s)")
