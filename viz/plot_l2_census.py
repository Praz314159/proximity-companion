"""Figures for the s=16 pointwise L^2 census (conj 7.1 ground truth).

Reads data/l2-census-s16/l2census_s16_shard{0,1}.jsonl +
l2census_s16_exact.json; caches the exact value-collision table for the
accident primes (l2census_s16_valcollisions.json); writes three PNGs
into experiments/viz/out/.
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../data/l2-census-s16")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

exact = {int(k): v for k, v in
         json.load(open(f"{DATA}/l2census_s16_exact.json")).items()}
rows = []
for sh in (0, 1):
    for line in open(f"{DATA}/l2census_s16_shard{sh}.jsonl"):
        rows.append(json.loads(line))
rows.sort(key=lambda r: r["p"])
P = np.array([r["p"] for r in rows])
A = {j: np.array([r["h"][str(j)][1] for r in rows]) for j in range(1, 9)}


def val_collisions():
    cache = f"{DATA}/l2census_s16_valcollisions.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    import vanish

    def zmul(vec, i):
        i %= 16
        s = 1
        if i >= 8:
            i, s = i - 8, -1
        out = [0] * 8
        for c, v in enumerate(vec):
            if v:
                d = c + i
                if d < 8:
                    out[d] += s * v
                else:
                    out[d - 8] -= s * v
        return out

    counts = [dict() for _ in range(9)]
    one = [1] + [0] * 7
    for sub in itertools.combinations(range(16), 8):
        e = [one] + [[0] * 8 for _ in range(8)]
        for i in sub:
            for c in range(8, 0, -1):
                if any(e[c - 1]):
                    r = zmul(e[c - 1], i)
                    e[c] = [a + b for a, b in zip(e[c], r)]
        for j in range(1, 9):
            counts[j][tuple(e[j])] = counts[j].get(tuple(e[j]), 0) + 1

    acc = sorted({int(r["p"]) for r in rows
                  if any(r["h"][str(j)][1] > exact[j]["M_inf"]
                         for j in range(1, 9))})
    table = []
    for p in acc:
        g = vanish.VsSpace(p, 16, 7).domain()[1]
        gp = [pow(g, c, p) for c in range(8)]
        ent = {"p": p}
        for j in range(1, 9):
            fib = {}
            for val in counts[j]:
                r_ = sum(cf * gp[c] for c, cf in enumerate(val)) % p
                fib[r_] = fib.get(r_, 0) + 1
            ent[str(j)] = max(fib.values())
        table.append(ent)
    json.dump(table, open(cache, "w"))
    return table


VC = val_collisions()

FLOOR_C, ACC_C, BULK_C = "#4477aa", "#cc3311", "#bbbbbb"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})

# ---- Fig 1: spectroscopy — A_j(p) vs p, floors + accidents ----------
fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.9), sharex=True)
for ax, j in zip(axes, [1, 2, 3, 4, 8]):
    fl = exact[j]["M_inf"]
    on = A[j] == fl
    ax.scatter(P[on], A[j][on], s=5, c="#999999", alpha=0.5,
               rasterized=True, lw=0)
    ax.scatter(P[~on], A[j][~on], s=14, c=ACC_C, zorder=3, lw=0)
    ax.axhline(fl, c=FLOOR_C, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"$j={j}$" + (r"  ($e_{s/2}$)" if j == 8 else ""),
                 fontsize=9)
    ax.set_xlabel("$p$")
    if j == 1:
        ax.set_ylabel("$A_j(p)$ (subsets)")
    ax.annotate(f"floor {fl}", (P[-1], fl), ha="right", va="bottom",
                fontsize=7, color=FLOOR_C)
fig.suptitle("s=16 pointwise census: every good prime to $10^6$ — "
             "grey = on intrinsic floor, red = accident", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(f"{OUT}/l2_spectroscopy_s16.png", dpi=110)
plt.close(fig)

# ---- Fig 2: K-ratio decay ------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for ent in VC:
    p = ent["p"]
    for j in range(1, 9):
        av = ent[str(j)]
        if av > 1:
            ratio = av / (1 + exact[j]["N"] / p)
            mk = "o" if av != 17 else "*"
            ax.scatter(p, ratio, s=(46 if av == 17 else 14),
                       c=ACC_C if av == 17 else "#666666",
                       marker=mk, lw=0, zorder=3 if av == 17 else 2)
ax.axhline(5.772, c=FLOOR_C, lw=0.8, ls="--")
ax.annotate("$K_{16} = 5.77$", (20, 5.9), color=FLOOR_C, fontsize=9)
ax.annotate("$(s{+}1)$-value collisions\n(die at $p=4993$)",
            (2100, 4.4), color=ACC_C, fontsize=8, ha="center")
ax.set_xscale("log")
ax.set_xlabel("$p$  (only the 25 accident primes shown; "
              "all other 9,736 primes have ratio $< 1$)")
ax.set_ylabel(r"$A_j^{\rm val}(p)\,/\,(1 + N_j/p)$")
ax.set_title("Conjecture 7.1 ratio at s=16: bounded by 5.77, "
             "collision species die out", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/l2_kratio_s16.png", dpi=110)
plt.close(fig)

# ---- Fig 3: excess quantization ------------------------------------
ex = []
for r in rows:
    for j in range(1, 9):
        d = r["h"][str(j)][1] - exact[j]["M_inf"]
        if d > 0 and r["p"] >= 193:
            ex.append(d)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
vals, cnts = np.unique(ex, return_counts=True)
ax.bar(vals, cnts, width=6, color=FLOOR_C)
for v in range(16, int(max(vals)) + 1, 16):
    ax.axvline(v, c="#dddddd", lw=0.6, zorder=0)
ax.set_xticks(range(0, int(max(vals)) + 1, 16))
ax.set_xlabel("subset-count excess over intrinsic floor  "
              "(gridlines at multiples of $s = 16$)")
ax.set_ylabel("occurrences")
ax.set_title("Excesses quantize in multiples of $s=16$ ($p \\geq 193$):\naccidents are whole dilation orbits", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/l2_quantization_s16.png", dpi=110)
plt.close(fig)

for f in os.listdir(OUT):
    if f.startswith("l2_"):
        kb = os.path.getsize(os.path.join(OUT, f)) / 1024
        print(f"{f}: {kb:.0f} KB")
