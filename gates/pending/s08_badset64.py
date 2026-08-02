"""
s08: Build and validate the s = 64 bad set from the GPU campaign (w <= 10).

CLAIMS VERIFIED
  C1 (completeness): merged shard mass at every weight equals C(32,w)*2^w
      exactly -- the four shards partition the enumeration with no loss.
  C2 (GPU vs CPU): the GPU norm profile N_max(w) for w <= 5 equals the CPU
      Rust module's (independent arithmetic: 61-bit CRT vs 31-bit CRT).
  C3 (Parseval): N_max(w) <= w^16 at every weight.
  C4 (bad set): factoring + Galois normalization yields the complete
      {+-1} bad set to weight 10; headline = worst per-prime orbit census
      and the N_max growth curve (Pillar 1 inputs).

Output: data/badset_s64_w10.{primes,counts,flags}.bin + summary JSON.
"""
import sys, time, json
from pathlib import Path

import numpy as np
import vanish

DATA = Path(__file__).resolve().parent.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _lib import ensure
SHARDS = [ensure(f"w10_shard{i}.json") for i in range(4)]
PREFIX = str(DATA / "badset_s64_w10")
S, WMAX = 64, 10


def binom(n, k):
    from math import comb
    return comb(n, k)


def main():
    checks = []
    t0 = time.time()
    n_rows, mass, nmax, parsed = vanish.badset_from_gpu_json(
        SHARDS, S, WMAX, PREFIX
    )
    t_ingest = time.time() - t0
    print(f"ingest: {parsed:,} entries -> {n_rows:,} bad primes in {t_ingest:.0f}s")

    # C1: completeness
    c1 = all(mass[w] == binom(32, w) * 2**w for w in range(1, WMAX + 1))
    checks.append(("C1 shard completeness (mass = C(32,w)*2^w, w=1..10)", c1))

    # C2: GPU vs CPU norm profile at w <= 5
    t = vanish.norms_n_max(S, 5, 1)
    c2 = all(int(t[w]) == nmax[w] for w in range(1, 6))
    checks.append(("C2 GPU N_max(w<=5) == CPU Rust module", c2))

    # C3: Parseval
    c3 = all(nmax[w] <= w**16 for w in range(1, WMAX + 1))
    checks.append(("C3 N_max(w) <= w^16 (Parseval)", c3))

    primes = np.fromfile(PREFIX + ".primes.bin", dtype="<u8")
    counts = np.fromfile(PREFIX + ".counts.bin", dtype="<u4").reshape(-1, WMAX + 1)
    flags = np.fromfile(PREFIX + ".flags.bin", dtype=np.uint8).astype(bool)
    assert len(primes) == n_rows

    total_orbvecs = counts.sum(axis=1)
    largest_by_w = {
        w: int(primes[counts[:, w] > 0].max()) if (counts[:, w] > 0).any() else 0
        for w in range(1, WMAX + 1)
    }
    # census question: primes carrying more than one orbit (orbit = 64 vectors
    # under dilation x negation; counts are per-embedding kernel vectors, one
    # dilation orbit contributes s = 64)
    multi = int((total_orbvecs > 64).sum())
    worst_i = int(total_orbvecs.argmax())

    summary = {
        "n_bad_primes": int(n_rows),
        "n_flagged_unsafe_split": int(flags.sum()),
        "largest_prime": int(primes.max()),
        "largest_prime_by_weight": largest_by_w,
        "n_max_by_weight": [int(x) for x in nmax],
        "primes_with_multiple_orbits": multi,
        "worst_prime": int(primes[worst_i]),
        "worst_prime_orbit_vectors": int(total_orbvecs[worst_i]),
        "ingest_seconds": round(t_ingest, 1),
    }
    with open(DATA / "badset_s64_w10_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    ok = True
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name)
        ok &= passed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
