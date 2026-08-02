"""
s11: SEALED out-of-sample predictions for the w=12 dataset.

Mechanism claim under test (thm:stack): all accidents at a prime are box
multiples of one primitive. Consequence: at a prime whose w<=8 accident
vectors we recover, the weight-11/12 accidents in the incoming dataset
must include every product m*u (m a small multiplier, u a recovered
vector) that lands in the +-1 box at weight 11 or 12 -- and per-prime
weight profiles must match.

This script recovers vectors at a fixed sample of multi-orbit primes,
enumerates predicted (p, weight, count) rows, and writes them BEFORE the
w=12 data is opened. Scoring happens in a later module against
badset_s64_w12; the predictions file is hashed here so the seal is
verifiable.
"""
import sys, json, time, random, hashlib
from pathlib import Path
import numpy as np
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s09", HERE / "s09_mechanism.py")
s09 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s09)

DATA = HERE.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _lib import ensure
P = str(DATA / "badset_s64_w10")

def negacyclic_mult_basis(u, a, sign):
    """sign * zeta^a * u in the half-basis Z^32 (zeta^32 = -1)."""
    v = np.zeros(32, dtype=np.int64)
    for i in range(32):
        if u[i] == 0: continue
        j = i + a; sg = sign
        while j >= 32: j -= 32; sg = -sg
        v[j] += sg * u[i]
    return v

def box_multiples(u, wlo, whi):
    """Products m*u with m of weight <= 2, landing in the +-1 box with
    weight in [wlo, whi]. Returns canonical orbit reps."""
    out = {}
    # weight-1 multipliers only rotate within the orbit (never change weight);
    # weight-2 multipliers m = s1*z^a + s2*z^b are the first nontrivial layer.
    for a in range(64):
        va = negacyclic_mult_basis(u, a % 32, 1 if a < 32 else -1)
        for b in range(a + 1, 64):
            vb = negacyclic_mult_basis(u, b % 32, 1 if b < 32 else -1)
            for s2 in (1, -1):
                v = va + s2 * vb
                if np.abs(v).max() <= 1:
                    w = int(np.abs(v).sum())
                    if wlo <= w <= whi:
                        out[s09.orbit_rep(v)] = w
    return out

def main():
    primes = np.fromfile(ensure("badset_s64_w10.primes.bin"), dtype="<u8")
    counts = np.fromfile(ensure("badset_s64_w10.counts.bin"), dtype="<u4").reshape(-1, 11)
    K = (counts.sum(axis=1) // 64)
    sel = np.where((K >= 2) & (counts[:, 9:].sum(axis=1) == 0) & (primes > 3.05e9))[0]
    random.seed(7)
    sample = [int(i) for i in random.sample(list(sel), 30)]
    preds = []
    t0 = time.time()
    for idx, i in enumerate(sample):
        p = int(primes[i])
        reps = {}
        for v in s09.find_vecs(p):
            reps.setdefault(s09.orbit_rep(v), v)
        predicted = {}
        for u in reps.values():
            for rep, w in box_multiples(np.array(u), 11, 12).items():
                predicted[rep] = w
        by_w = {}
        for w in predicted.values():
            by_w[w] = by_w.get(w, 0) + 1
        preds.append({
            "p": p,
            "known_orbits_w8": len(reps),
            "predicted_new_orbits": {str(w): c for w, c in sorted(by_w.items())},
        })
        print(f"{idx+1}/30 p={p:,}: known={len(reps)} predicted w11/12 orbits={by_w}"
              f" ({time.time()-t0:.0f}s)", flush=True)
    blob = json.dumps(preds, indent=2, sort_keys=True)
    out = DATA / "s11_predictions_w12.json"
    out.write_text(blob)
    print("\nSEAL sha256:", hashlib.sha256(blob.encode()).hexdigest())
    print(f"predictions for {len(preds)} primes written to {out}")

if __name__ == "__main__":
    sys.exit(main())
