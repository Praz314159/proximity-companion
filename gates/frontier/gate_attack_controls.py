"""Gate: the attack battery's controls (ATTACK-2026-08-21.md sec 3).

The core-residual decoder (vanish.list_decode_paired) must equal the
exact information-set engine wherever both run, and behave correctly
on the degenerate words, before any s = 64 number from
attack/run_battery.py is quoted.

C1  codeword: list exactly itself.
C2  distance-one word: list exactly the codeword (unique decoding).
C3  random words: small lists, and equal to the engine's.
C5  full equality with vanish.list_decode at (32,15,21) on the whole
    word battery (top, flip, spike4, bucket2, rational, randoms,
    codeword, near word) — the exact engine enumerates C(32,15) =
    565M information sets per word, so this leg is the gate's cost.
Plus a planted control: a codeword corrupted to agreement exactly t
must be found.

C4 of the plan (bucket list == tier-law count) runs at the bucket's
own threshold, below the fiber count, where the paired decoder does
not apply; the bucket word enters C5's equality set instead, and the
tier-law bridge remains the Rust decode test's exactness pin.
"""

GATE = {
    "labels": ["splice:attack-controls"],
    "notes": "core-residual decoder == exact engine at (32,15,21) on the "
             "battery words; degenerate words correct; planted word found",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": ["attack-s64"],
    "instruments": ["vanish.list_decode_paired", "vanish.list_decode",
                    "vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_attack_controls.py",
}

import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "attack"))
import words as W

import vanish

checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)


def lex(rows):
    return sorted(tuple(int(v) for v in r) for r in rows)


p, s, k, t = 65537, 32, 15, 21
pairs = W.paired_domain(p, s)
rng = random.Random(2)

# battery words
battery = [W.top(p, s, pairs), W.flip(p, s, pairs), W.spike_record(p, s, pairs),
           W.bucket(p, s, pairs, 2), W.rational(p, s, pairs)]
battery += [W.random_word(p, s, seed) for seed in (10, 11, 12)]

# a codeword and its distance-one neighbour
coeffs = [rng.randrange(p) for _ in range(k)]
cw = [sum(c * pow(x, j, p) for j, c in enumerate(coeffs)) % p for x in pairs]
near = list(cw)
near[5] = (near[5] + 1) % p
battery += [("codeword", cw), ("near", near)]

t0 = time.time()
for name, w in battery:
    exact = lex(vanish.list_decode(p, pairs, k, w, t))
    got = lex(vanish.list_decode_paired(p, pairs, k, w, t))
    check(f"C5 {name}: paired == engine ({len(got)} members)", got == exact)

check("C1 codeword: list is exactly itself",
      lex(vanish.list_decode_paired(p, pairs, k, cw, t)) == [tuple(cw)])
check("C2 distance-one word: list is exactly the codeword",
      lex(vanish.list_decode_paired(p, pairs, k, near, t)) == [tuple(cw)])

# planted control at agreement exactly t
w = list(cw)
for i in range(s - t):
    w[i] = (w[i] + 1 + i) % p
got = lex(vanish.list_decode_paired(p, pairs, k, w, t))
check("planted corrupted codeword at agreement t is found", tuple(cw) in got)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
sys.exit(0 if all(checks) else 1)
