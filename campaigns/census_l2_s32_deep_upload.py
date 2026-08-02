"""Deep die-out hunt at s = 32: primes 2^24 < p < 2^31 (sort path).

The main census found accident mass riding the 1/p envelope with true
tail accidents past p = 6.1e6, and no die-out below 2^24. This probe
takes ~12 log-spaced good primes up to 2^31 and measures the informative
coordinates only: j in {1, 4, 7, 8, 9, 12, 15} (the late-tail coords
with trustworthy plateau floors) plus j = 16 (Burnside anchor — must
sit at 18,784,170 exactly, a correctness check at every prime).

Sort-path memory: one column at a time (601M x int64 = 4.8 GB device).

Usage: census_l2_s32_deep.py --shard {0,1}
Output: /workspace/out/l2census_s32_deep_shard{i}.jsonl
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/workspace")
from cloud_engine import CloudEngine  # noqa: E402

COLS = [2, 3, 5, 6, 16]  # v2: the conjugate-pair reps unmeasured in v1
FLOORS = {2: 3014, 3: 12870, 5: 12870, 6: 2630, 16: 18784170}  # TRUE floors (exact preamble)


def is_prime(n):
    if n < 2 or n % 2 == 0:
        return n == 2
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def schedule():
    ps = []
    for e in [24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 30, 31]:
        t = int(2 ** e)
        t += (1 - t) % 32  # next n = 1 mod 32
        while not is_prime(t):
            t += 32
        ps.append(t)
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1])
    args = ap.parse_args()
    mine = schedule()[args.shard:: 2]
    print(f"shard {args.shard}: primes {mine}", flush=True)

    out = open(f"/workspace/out/l2census_s32_deepv2_shard{args.shard}.jsonl",
               "w")
    for p in mine:
        t0 = time.time()
        eng = CloudEngine(p, 32, 15, chunk=1 << 21, light=True)
        eng.verify_pins(n=8)
        h = {}
        for j in COLS:
            vh = eng.value_histograms(cols=[j], top=3)[j]
            h[j] = [vh["distinct"], vh["max_mult"], vh["top"]]
            ex = vh["max_mult"] - FLOORS[j]
            if j == 16:
                assert vh["max_mult"] == FLOORS[16], \
                    f"Burnside anchor broken at p={p}!"
            if ex > 0:
                print(f"  p={p} j={j}: A={vh['max_mult']} "
                      f"(excess {ex}, {100 * ex / FLOORS[j]:.3f}%)",
                      flush=True)
        out.write(json.dumps({"p": p, "h": h}) + "\n")
        out.flush()
        print(f"p={p} done ({time.time() - t0:.0f}s)", flush=True)
    out.close()
    print(f"DEEPV2-{args.shard}-DONE", flush=True)


if __name__ == "__main__":
    main()
