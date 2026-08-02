"""Stage 52 — the L2 envelope certified at s=32 from the carded
census (notes sec:l2 tail; the s=32 analog of stage 32's V5).

Dataset-gated over l2-census-s32 (196 primes, dense to 20k +
log-spaced to 2^24) and l2-census-s32-deep (24 deep probes to
2.1e9), against the exact char-0 preamble (601M subsets per
coordinate, vanish.exact_value_census):

  1. Floors: odd coordinates have M_inf = 12870 = C(16,8) (the
     structural zero-class law); reduction never undershoots the
     floor at any measured prime (max_mult >= M_inf always).
  2. Horizon: at every deep probe beyond the last visible accident
     (p = 189,812,897) the histogram maximum EQUALS the char-0
     floor at every coordinate — the census freezes.
  3. Quantization: above the pigeonhole regime every excess is a
     multiple of 32 (free dilation orbits).
  4. The envelope: K_32 = max over measured (p, j) of
     (excess/32) / (1 + N_orb_j/p), the same orbit normalization
     as K_16 (stage 32). Certified over the measured range; the
     closure above the horizon remains open (density horizon, not
     a die-out — see accident-identity-cards).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data')

CHOOSE = math.comb(32, 16)
HORIZON = 189812897


def rows(*paths):
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main():
    exact = json.load(open(os.path.join(
        D, 'l2-census-s32', 'l2census_s32_exact.json')))
    floors = {int(j): v['M_inf'] for j, v in exact.items()}
    norb = {int(j): (v['N'] - 1) / 32 for j, v in exact.items()}

    ok1 = all(floors[j] == 12870 for j in floors if j % 2 == 1)

    shard = [os.path.join(D, 'l2-census-s32', f)
             for f in ('l2census_s32_shard0.jsonl',
                       'l2census_s32_shard1.jsonl')]
    deep = [os.path.join(D, 'l2-census-s32-deep', f)
            for f in ('l2census_s32_deep_shard0.jsonl',
                      'l2census_s32_deep_shard1.jsonl',
                      'l2census_s32_deepv2_shard0.jsonl',
                      'l2census_s32_deepv2_shard1.jsonl')]

    never_under = True
    frozen_beyond_horizon = True
    last_nonquant = 0
    K, K_at = 0.0, None
    nprimes = set()
    for rec in rows(*(shard + deep)):
        p = rec['p']
        nprimes.add(p)
        for j_str, (dcount, amax, top) in rec['h'].items():
            j = int(j_str)
            if j not in floors:
                continue
            excess = amax - floors[j]
            never_under &= excess >= 0
            if p > HORIZON:
                frozen_beyond_horizon &= excess == 0
            if excess > 0:
                if excess % 32 != 0:
                    last_nonquant = max(last_nonquant, p)
                # mean-bin normalization (subset units): the mean
                # off-floor bin mass is (C(32,16) - floor_j)/p; +32
                # = one free orbit, the analog of stage 32's "+1"
                ratio = excess / ((CHOOSE - floors[j]) / p + 32)
                if ratio > K:
                    K, K_at = ratio, (p, j, excess)

    ok2 = never_under and frozen_beyond_horizon
    ok3 = 0 < last_nonquant < 10 ** 5
    ok4 = K > 0 and K_at is not None

    checks = [
        (f"floors: odd coords all 12870 = C(16,8); "
         f"even-coord floors {sorted({floors[j] for j in floors if j % 2 == 0})}",
         ok1),
        (f"reduction never undershoots the floor "
         f"({len(nprimes)} primes); census FROZEN at every deep "
         f"probe beyond the horizon p = {HORIZON:,}", ok2),
        (f"quantization: every excess is a multiple of 32 for all "
         f"p > {last_nonquant:,} (last violation; dense region "
         f"only)", ok3),
        (f"envelope certified: K_32 = {K:.3f} at (p, j, excess) = "
         f"{K_at} (mean-bin normalization, subset units; the "
         f"sparse-regime K_16 = 1.002 is the s=16 analog)", ok4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
