"""Hybrid sweep — map L(c, E) for the odd-channel composition family.

The (32, 15, 17) record word (L = 2423) is w(x) = E*(x^2) + x*T_1(x^2)
with T_c(y) = y^7 + zeta^c y^15 (the Theorem B_mult top word of (16, 8)
at class c; verify_odd_channel.py pins this) and E* a dense even
channel. The fold-splits of the two L = 2202 attractor words show FULL
odd-channel support, so they are NOT members of this family — this
sweep maps what the family itself produces: all 16 classes c crossed
with 4 even-channel tunings, decoded at t = 17.

Questions: is L(c, E) quantized, is 2423 the family ceiling, does the
class c matter at all (dilation symmetry says the T-classes are
equivalent up to domain rotation — but E breaks that symmetry, so the
JOINT class structure is the observable), and how far does E = 0 (the
pure composed word) fall below the tuned E*?

Runs on the pod: /workspace/hybrid_sweep.py, needs
/workspace/word_L2423_s114.json and decode_gpu.py on path.
"""
import json
import random
import sys

sys.path.insert(0, "/workspace")
from decode_gpu import gpu_list_size  # noqa: E402

import vanish  # noqa: E402

W = json.load(open("/workspace/word_L2423_s114.json"))
p, s, k, t = W["p"], 32, 15, 17
vs32 = vanish.VsSpace(p, s, k)
dom = vs32.domain()
dom16 = vanish.VsSpace(p, 16, 7).domain()
inv2 = pow(2, p - 2, p)

# Split the CANONICAL LIFT, not the raw word: the raw word differs from
# the lift by a codeword, which contaminates both channels (first launch
# of this sweep returned L = 0 everywhere for exactly this reason).
wt = vs32.word(vs32.syndrome(W["w"]))
Estar, wo = {}, {}
for i in range(16):
    x = dom[i]
    y = x * x % p
    Estar[y] = (wt[i] + wt[i + 16]) * inv2 % p
    wo[y] = (wt[i] - wt[i + 16]) * pow(2 * x % p, p - 2, p) % p

# odd-channel scale: T in the lift is co7 * (y^7 + zeta^c y^15); keep
# that scale so the c = 1 gate reproduces the lift exactly
sinv = pow(16, p - 2, p)
co7 = 0
for i, y in enumerate(dom16):
    co7 = (co7 + wo[y] * dom16[(16 - (i * 7) % 16) % 16]) % p
co7 = co7 * sinv % p

# even-channel tunings: values at y in dom16
rng = random.Random(0)
tunings = {
    "Estar": Estar,
    "zero": {y: 0 for y in dom16},
    "rand": {y: rng.randrange(p) for y in dom16},
    "Estar2x": {y: 2 * v % p for y, v in Estar.items()},
}

zeta = dom16[1]


def hybrid(c, E):
    zc = pow(zeta, c, p)
    Tc = {y: co7 * (pow(y, 7, p) + zc * pow(y, 15, p)) % p for y in dom16}
    return [(E[x * x % p] + x * Tc[x * x % p]) % p for x in dom]


# gate: the (c = 1, Estar) hybrid must BE the canonical lift, and decode
# to the record L = 2423 — otherwise the sweep is measuring nothing
w_gate = hybrid(1, Estar)
assert w_gate == list(wt), "reconstruction gate: hybrid(1, Estar) != lift"
L_gate = gpu_list_size(p, dom, w_gate, k, t)
if isinstance(L_gate, tuple):
    L_gate = L_gate[0]
print(f"GATE hybrid(1, Estar): lift reproduced, L = {int(L_gate)} "
      f"(expect 2423)", flush=True)
assert int(L_gate) == 2423, f"gate decode {L_gate} != 2423"

results = {}
for c in range(16):
    for name, E in tunings.items():
        w = hybrid(c, E)
        L = gpu_list_size(p, dom, w, k, t)
        if isinstance(L, tuple):
            L = L[0]
        results[f"{c}:{name}"] = int(L)
        print(f"c={c} E={name} L={int(L)}", flush=True)

json.dump({"p": p, "s": s, "k": k, "t": t, "results": results},
          open("/workspace/out/hybrid_sweep_results.json", "w"))
print("SWEEP-DONE", flush=True)
