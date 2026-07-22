"""Atlas instruments — exploratory figures over the full-spectrum census.

Reads landscape/census_zoo_scaling.json (all p < 1e5). Four instruments:

  atlas_spectroscopy  — extra-orbit counts vs p per s: the accident spectrum
  atlas_threshold     — jump fraction vs p: the sliding height cutoff
  atlas_quantization  — distribution of jump sizes in orbit units
  atlas_series        — structural series across s (additive + quarter-fold
                        + top-class correction) for formula hunting

These are instruments, not presentation graphics: they exist to make
unexplained regularity visible. Outputs PNG+PDF into viz/atlas/.
"""
import json
import math
import os
from collections import defaultdict
from statistics import mode

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from math import comb

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#1c1e21", "#5a6067", "#e5e8eb"
SEQ = LinearSegmentedColormap.from_list(
    "seqblue", ["#9dc4f1", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "atlas")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.8, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})


def clean(ax, ygrid=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


rows = json.load(open(os.path.join(HERE, "..", "landscape",
                                   "census_zoo_scaling.json")))
S_LIST = sorted({r["s"] for r in rows})
by = defaultdict(list)
for r in rows:
    by[(r["s"], r["j"])].append((r["p"], r["zero_fiber"]))

struct, devs = {}, defaultdict(list)
for (s, j), pts in by.items():
    if j == s // 2:
        continue
    big = [zf for p, zf in pts if p > 50000] or [zf for p, zf in pts]
    struct[(s, j)] = mode(big)
    for p, zf in pts:
        devs[(s, j)].append((p, zf - struct[(s, j)]))


# ---- A1: accident spectroscopy ---------------------------------------------
def a1():
    show = [s for s in (12, 16, 20, 24) if (s, 1) in struct]
    fig, axes = plt.subplots(len(show), 1, figsize=(6.4, 1.75 * len(show)),
                             sharex=True)
    for ax, s in zip(axes, show):
        for j, col, ms in ((1, BLUE, 11), (2, ORANGE, 8)):
            pts = [(p, d // s) for p, d in devs.get((s, j), []) if d > 0]
            if pts:
                ax.scatter([p for p, _ in pts], [o for _, o in pts],
                           s=ms, color=col, lw=0, zorder=3,
                           label=f"$e_{{{j}}}$" if s == show[0] else None)
        r_ = s // 2
        pp = [10 ** (e / 20) for e in range(20, 101)]
        ax.plot(pp, [comb(s, r_) / (s * p_) for p_ in pp], "--",
                color=INK2, lw=0.9, zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0.6)
        ax.text(0.99, 0.85, f"s = {s}", transform=ax.transAxes, ha="right",
                fontsize=9, color=INK)
        if s in (22, 24):
            ax.text(0.99, 0.62, "coverage partial (full spectrum running)",
                    transform=ax.transAxes, ha="right", fontsize=7,
                    color=INK2)
        clean(ax)
    axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    axes[-1].set_xlabel("p  (all primes $\\equiv$ 1 mod s below $10^5$)")
    fig.supylabel("accident size (extra dilation orbits)", fontsize=9)
    fig.suptitle("Accident spectroscopy: jumps are whole orbits; the "
                 "envelope is the\nvolume law $\\binom{s}{s/2}/(sp)$ "
                 "(dashed), with a thin arithmetic tail", fontsize=10,
                 y=1.0)
    save(fig, "atlas_spectroscopy")


# ---- A2: the sliding threshold ---------------------------------------------
def a2():
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ss = [s for s in S_LIST if s >= 12]
    for i, s in enumerate(ss):
        pool = defaultdict(lambda: [0, 0])
        for j in range(1, s // 2):
            for p, d in devs.get((s, j), []):
                b = round(math.log10(p) * 3) / 3
                pool[b][0] += 1
                pool[b][1] += d != 0
        xs = sorted(pool)
        ax.plot([10 ** b for b in xs],
                [100 * pool[b][1] / pool[b][0] for b in xs],
                color=SEQ(i / max(len(ss) - 1, 1)), lw=1.6,
                label=f"s={s}", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("p")
    ax.set_ylabel("primes with any coordinate accident (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("The accident threshold slides right as s grows",
                 fontsize=10)
    clean(ax)
    save(fig, "atlas_threshold")


# ---- A3: quantization ladder ------------------------------------------------
def a3():
    orbit_counts = defaultdict(int)
    total, nonmult, neg = 0, 0, 0
    for (s, j), dv in devs.items():
        for p, d in dv:
            if d == 0:
                continue
            total += 1
            nonmult += d % s != 0
            neg += d < 0
            if d > 0 and d % s == 0:
                orbit_counts[d // s] += 1
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ks = sorted(orbit_counts)
    ax.scatter(ks, [orbit_counts[k] for k in ks], s=14, color=BLUE, lw=0,
               zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("accident size (extra orbits, all s pooled)")
    ax.set_ylabel("occurrences")
    ax.text(0.98, 0.9,
            f"{total} accidents: {total-nonmult} exact multiples of s\n"
            f"({neg} negative: s=22/24 partial-coverage baselines)",
            transform=ax.transAxes, ha="right",
            fontsize=8.5, color=INK2)
    ax.set_title("Accidents are quantized: whole dilation orbits only",
                 fontsize=10)
    clean(ax)
    save(fig, "atlas_quantization")


# ---- A4: structural series --------------------------------------------------
def a4():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))
    ss = [s for s in S_LIST if (s, 1) in struct]
    # (a) additive series vs the antipodal baseline
    ax = axes[0]
    xs = [s for s in ss]
    ys = [struct[(s, 1)] for s in xs]
    ax.plot(xs, ys, "o-", color=BLUE, lw=1.4, ms=4, zorder=3,
            label="measured")
    base_x = [s for s in xs if (s // 2) % 2 == 0]
    ax.plot(base_x, [comb(s // 2, s // 4) for s in base_x], "s--",
            color=ORANGE, lw=1.1, ms=3.5, zorder=2,
            label="antipodal $\\binom{s/2}{s/4}$")
    ax.set_yscale("log")
    ax.set_xlabel("s")
    ax.set_title("additive $e_1$: Lam–Leung series", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5)
    clean(ax)
    # (b) quarter-fold coordinate series
    ax = axes[1]
    qx = [s for s in ss if s % 4 == 0]
    ax.plot(qx, [struct[(s, s // 4)] for s in qx], "o-", color=BLUE,
            lw=1.4, ms=4, zorder=3)
    for s in qx:
        ax.annotate(str(struct[(s, s // 4)]), (s, struct[(s, s // 4)]),
                    (0, 6), textcoords="offset points", ha="center",
                    fontsize=7.5, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("s")
    ax.set_title("quarter-fold $e_{s/4}$: formula open", fontsize=9.5)
    clean(ax)
    # (c) top-class correction vs s
    ax = axes[2]
    tops = {}
    for r in rows:
        tops[(r["s"], r["p"])] = r["top_class"]
    corr = {}
    for s in ss:
        sp = sorted(((p, v) for (ss_, p), v in tops.items() if ss_ == s),
                    reverse=True)
        vals = [v for p, v in sp if p > 50000] or [v for p, v in sp[:8]]
        corr[s] = mode(vals) - comb(s, s // 2) / s
    ax.bar(list(corr), [corr[s] for s in corr], width=1.1, color=BLUE,
           zorder=3)
    ax.set_xlabel("s")
    ax.set_title("top class $-\\ \\binom{s}{s/2}/s$ (Ramanujan term)",
                 fontsize=9.5)
    clean(ax)
    save(fig, "atlas_series")


if __name__ == "__main__":
    a1(); a2(); a3(); a4()
    # threshold table for the record
    print("\nmax accident prime H(s) per s:")
    H = defaultdict(int)
    for (s, j), dv in devs.items():
        for p, d in dv:
            if d != 0:
                H[s] = max(H[s], p)
    for s in sorted(H):
        print(f"  s={s}: H = {H[s]}")
