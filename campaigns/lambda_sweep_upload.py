"""Lambda-resonance profile of the spiked composition (32, 15, 17).

hybrid_sweep + the impulse identification reduced the L = 2423 record to
a ONE-PARAMETER family:

    w_m(x) = x * T_1(x^2) + m * lambda* * (e_14 + e_30)

with T_1 the (16, 8) top word at class 1, lambda* = 2111561742 the
resonant spike weight, and e_i coordinate impulses at the antipodal
pair x^2 = dom16[14]. Known: L(0) = 0 (pure composed), L(1) = 2423
(the record), L(2) = 42. This sweep maps L(m) over small integers,
mu_16 multiples, and random field elements — is the resonance a delta,
a subgroup pattern, or a curve?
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
LAM = 2111561742

wt = vs32.word(vs32.syndrome(W["w"]))
wo = {}
for i in range(16):
    x = dom[i]
    y = x * x % p
    wo[y] = (wt[i] - wt[i + 16]) * pow(2 * x % p, p - 2, p) % p
composed = [x * wo[x * x % p] % p for x in dom]


def decode(w):
    L = gpu_list_size(p, dom, w, k, t)
    return int(L[0] if isinstance(L, tuple) else L)


# gate: m = 1 must give the record back
w1 = list(composed)
w1[14] = (w1[14] + LAM) % p
w1[30] = (w1[30] + LAM) % p
Lg = decode(w1)
print(f"GATE m=1: L = {Lg} (expect 2423)", flush=True)
assert Lg == 2423

zeta16 = dom16[1]
rng = random.Random(1)
ms = ([("int", m) for m in range(16)]
      + [("mu16", pow(zeta16, j, p)) for j in range(1, 16)]
      + [("inv", pow(m, p - 2, p)) for m in range(2, 8)]
      + [("rand", rng.randrange(1, p)) for _ in range(12)])

results = {}
for tag, m in ms:
    w = list(composed)
    add = m * LAM % p
    w[14] = (w[14] + add) % p
    w[30] = (w[30] + add) % p
    L = decode(w)
    results[f"{tag}:{m}"] = L
    print(f"m({tag})={m} L={L}", flush=True)

json.dump({"p": p, "lambda_star": LAM, "results": results},
          open("/workspace/out/lambda_sweep_results.json", "w"))
print("LAMBDA-DONE", flush=True)
