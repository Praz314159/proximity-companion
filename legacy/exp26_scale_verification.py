"""
Experiment 26: scale-audit of the notes' claims on the vanish sweep API.

A. Closure/anatomy law: decompose at ALL 23,194 bad-set primes vs the corrected
   dataset's predictions; 200 random clean primes must give exactly 12870.
B. Ladder exactness (Theorems A+C) at scale: 100 tier-1-certified primes
   > 2^49: rung bucket == M_struct for every q = 1..8.
C. L2 conjecture: R1(p) / max(R1_struct, C(s,r)^2/p) over the FULL 1622-prime
   sweep (exact u128 second moments) — record the worst ratio.
D. Toy law at s = 32 (second size): occ(p)/p vs min(1, classes/p) on the sweep.
"""
import json, random
from math import comb
import vanish

random.seed(5)
S, R = 32, 16
M0, CS = comb(16, 8), comb(32, 16)
R1S = sum(comb(16, w) * 2**w * comb(16 - w, (16 - w) // 2) ** 2
          for w in range(0, 17, 2))
CLASSES = 21523361
rep = {}

# --- A ---------------------------------------------------------------------
bad = {int(p): {int(w): c for w, c in wc.items()}
       for p, wc in json.load(open("data/badset_s32.json"))["primes"].items()}
mism = 0
for p, wc in bad.items():
    pred = M0 + sum(c * comb(16 - w, (16 - w) // 2)
                    for w, c in wc.items() if w % 2 == 0)
    if vanish.decompose_bucket_q1(p, S, R, 0)[0] != pred:
        mism += 1
clean_bad = 0
tested = 0
while tested < 200:
    p = random.randrange(2**31, 2**33) | 1
    p += (1 - p) % 32
    if vanish.is_prime(p) and p not in bad:
        tested += 1
        if vanish.decompose_bucket_q1(p, S, R, 0)[0] != M0:
            clean_bad += 1
rep["A_closure"] = f"{len(bad)} bad-set primes: {mism} mismatches; " \
                   f"200 clean primes: {clean_bad} failures"
print("A:", rep["A_closure"], flush=True)

# --- B ---------------------------------------------------------------------
fails, found = 0, 0
p = 2**49 + 1
while found < 100:
    p += (1 - p) % 32 or 32
    while not vanish.is_prime(p):
        p += 32
    if vanish.certify_q1(p, S, R)[0] == 1:
        found += 1
        for q in range(1, 9):
            lam = vanish.rung_lambda_e(p, S, R, q)
            if vanish.bucket_e(p, S, R, lam) != vanish.m_struct(S, R, q):
                fails += 1
    p += 32
rep["B_ladder"] = f"100 tier-1 primes > 2^49, q=1..8: {fails} failures"
print("B:", rep["B_ladder"], flush=True)

# --- C, D on the full sweep --------------------------------------------------
primes = [p for p in range(33, 300000, 32) if vanish.is_prime(p)]
rows = vanish.sweep_stats_q1(S, R, primes)
worstL2, worstL2p, worstToy = 0.0, 0, 0.0
for p, mx, arg, occ, tot, m2 in rows:
    assert tot == CS
    r1 = m2 / max(R1S, CS**2 / p)
    if r1 > worstL2:
        worstL2, worstL2p = r1, p
    dev = abs(occ / p - min(1.0, CLASSES / p))
    worstToy = max(worstToy, dev)
rep["C_L2"] = f"{len(rows)} primes: worst R1 ratio {worstL2:.4f} at p={worstL2p}"
rep["D_toy"] = f"worst |occ/p - min(1, classes/p)| = {worstToy:.5f}"
print("C:", rep["C_L2"], flush=True)
print("D:", rep["D_toy"], flush=True)
json.dump(rep, open("data/exp26_report.json", "w"), indent=1)
print("AUDIT COMPLETE")
