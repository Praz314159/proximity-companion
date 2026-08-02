"""Stage 64 — rung 4 (128 -> 64) of Hypothesis J: the fourth point
of the square-root law (dataset hypj-rungs; notes
sec:induction-draft growth laws).

N(128) = 3,758,482,820 was computed on the pod (triple-prime keyed
MITM join over 2^31/2^32 halves, ZERO third-prime mismatches;
gated: the identical GPU pipeline reproduced the stage-62 pin
N(64) = 26,084 before launch). This stage: recomputes P(128)
exactly by DP (laptop), gates N against the carded record, and
pins the four-rung growth laws:

  exponents log N / log ensemble = 0.585, 0.518, 0.521, 0.533
  (the sqrt law within ~0.04 over 11 orders of magnitude; the
  slight rung-4 uptick honestly recorded);
  N/P = 1.6, 0.232, 2.78e-3, 2.63e-7 (census-bin dominance:
  Hypothesis J at the extremal word with constant -> 1).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rec = json.load(open(os.path.join(
        HERE, '..', 'data', 'hypj-rungs', 'rung4_n128.json')))
    dp = [[0] * 64 for _ in range(32)]
    dp[0][0] = 1
    for e in range(1, 64):
        for j in range(30, -1, -1):
            row, nxt = dp[j], dp[j + 1]
            for s_ in range(64):
                if row[s_]:
                    nxt[(s_ + e) % 64] += row[s_]
    P128 = dp[31][32]
    N128 = rec['N']
    ens = math.comb(63, 32)
    expo = math.log(N128) / math.log(ens)
    ok = (P128 == rec['P'] == 14317376105810133
          and N128 == 3758482820
          and rec['third_prime_mismatches'] == 0
          and P128 + N128 == rec['J_top']
          and abs(expo - 0.5331) < 5e-4)
    ratios = [8 / 5, 94 / 405, 26084 / 9392085, N128 / P128]
    mono = all(a > b for a, b in zip(ratios, ratios[1:]))
    ok = ok and mono
    print(f"[{'PASS' if ok else 'FAIL'}] rung 4: P(128) = "
          f"{P128:,} (DP, exact); N(128) = {N128:,} (carded, "
          f"0 mismatches); J_32 = {P128 + N128:,}; exponent "
          f"{expo:.4f}; N/P strictly decreasing "
          f"({', '.join(f'{r:.3g}' for r in ratios)})")
    print("ALL PASS" if ok else "1 FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
