"""Pod CPU-side job: the s = 64 tower certificates at the named primes,
weight reach 12 (the GPU-table-era coverage target, now in-process via
the sort-join census). Runs on the pod's vCPUs while the GPU carries
the rank-3 campaign; emits JSON.
"""
import json
import time

import vanish

OUT = "/workspace/certify64.json"
results = {}
for name, p in (("KOALABEAR", vanish.KOALABEAR),
                ("BABYBEAR", vanish.BABYBEAR)):
    t0 = time.time()
    levels = vanish.certify_clean(p, 64, 12)
    results[name] = {
        "p": p, "wmax_large": 12,
        "levels": [{"s": s, "tier": tier, "census": census}
                   for s, tier, census in levels],
        "seconds": round(time.time() - t0, 1),
    }
    print(name, results[name], flush=True)
json.dump(results, open(OUT, "w"), indent=1)
print("written", OUT)
