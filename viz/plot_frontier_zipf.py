"""
Exploratory visualizations from the s=64 campaign data.

Figure 1 (frontier): the full 14.9M-prime population of the w<=10 bad set,
as a (birth weight x log10 p) density map with the Parseval frontier w^16
and the measured N_max(w) overlaid. The anticorrelation law drawn as a
population, not just maxima.

Figure 2 (zipf): degeneracy of cyclotomic norm values -- how many +-1
vectors share each norm -- from one GPU shard (unbiased 1/4 sample of
supports; within-shard degeneracy slightly understates the global figure).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

# dataviz palette
BLUE, AQUA = "#2a78d6", "#1baf7a"
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
BLUES = LinearSegmentedColormap.from_list("seqblue", ["#fcfcfb", "#c9ddf5", "#7db3e8", "#2a78d6", "#123e78"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e8e7e4", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11,
})

# ---------- Figure 1: birth-weight frontier ----------
primes = np.fromfile(DATA / "badset_s64_w10.primes.bin", dtype="<u8")
counts = np.fromfile(DATA / "badset_s64_w10.counts.bin", dtype="<u4").reshape(-1, 11)
birth = np.argmax(counts[:, 1:] > 0, axis=1) + 1  # first weight present
logp = np.log10(primes.astype(np.float64))

fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
nbins = 220
lo, hi = logp.min(), logp.max()
edges = np.linspace(lo, hi, nbins + 1)
grid = np.zeros((8, nbins))
for i, w in enumerate(range(3, 11)):
    m = birth == w
    if m.any():
        row, _ = np.histogram(logp[m], bins=edges)
        # row-normalize: the phenomenon is WHERE each weight's population
        # sits within its own range, not the (wildly different) row totals
        grid[i] = row / row.max()
im = ax.pcolormesh(edges, np.arange(2.5, 11.5, 1)[: grid.shape[0] + 1], grid,
                   cmap=BLUES, vmin=0, vmax=1, rasterized=True)
# Parseval frontier p = w^16 and measured N_max(w), direct-labeled
wgrid = np.linspace(2.8, 10.4, 200)
ax.plot(16 * np.log10(wgrid), wgrid, color=INK, lw=1.4, ls="--")
ax.annotate("Parseval frontier  $p = w^{16}$", xy=(13.1, 6.0), rotation=38,
            color=INK, fontsize=10, ha="center")
with open(DATA / "badset_s64_w10_summary.json") as f:
    nmax = json.load(f)["n_max_by_weight"]
meas_w = [w for w in range(3, 11) if nmax[w] > 0]
ax.plot([np.log10(nmax[w]) for w in meas_w], meas_w, color=AQUA, lw=2.0,
        marker="o", ms=5)
ax.annotate("measured $N_{\\max}(w)$", xy=(15.4, 8.6), rotation=52,
            color=AQUA, fontsize=10, ha="center")
ax.annotate("sparse stripes = individual primes\n(low weights have few norms)",
            xy=(4.6, 4.0), color=MUTED, fontsize=8.5, ha="center", style="italic")
ax.set_xlabel("$\\log_{10} p$")
ax.set_ylabel("birth weight (smallest $w$ reaching $p$)")
ax.set_title("Bad primes crowd against the Parseval frontier ($s=64$, all 14.9M primes)",
             fontsize=12, color=INK, pad=12)
cb = fig.colorbar(im, ax=ax, pad=0.015)
cb.set_label("population density (share of row peak)", color=MUTED)
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "frontier_population.png", bbox_inches="tight")
fig.savefig(HERE / "frontier_population.pdf", bbox_inches="tight")
print("frontier: rows", len(primes), "-> saved viz/frontier_population.png")

# ---------- Figure 2: norm degeneracy Zipf ----------
with open(DATA / "w10_shard0.json") as f:
    table = json.load(f)
mult = np.fromiter((sum(v.values()) for v in table.values()), dtype=np.int64, count=len(table))
del table
vals, freq = np.unique(mult, return_counts=True)

fig2, ax2 = plt.subplots(figsize=(8.4, 5.2), dpi=200)
# the comb: degeneracies arrive in whole symmetry orbits of ~512 vectors
for k in range(1, 24):
    ax2.axvline(512 * k, color="#c9ddf5", lw=0.9, zorder=1)
ax2.scatter(vals, freq, s=13, color=BLUE, alpha=0.7, edgecolors="none", zorder=3)
for k, label in [(1, "1 orbit"), (2, "2"), (3, "3"), (4, "4")]:
    peak = freq[(vals >= 512 * k - 30) & (vals <= 512 * k + 30)]
    if len(peak):
        ax2.annotate(label, xy=(512 * k, peak.max() * 1.8), ha="center",
                     color=INK, fontsize=9.5)
# envelope over its fitted domain only
mfit = (vals >= 512) & (freq >= 3)
a, b = np.polyfit(np.log10(vals[mfit]), np.log10(freq[mfit]), 1)
xs = np.logspace(np.log10(512), np.log10(vals.max()), 100)
ax2.plot(xs, 10**b * xs**a, color=AQUA, lw=1.6, ls="--", zorder=2)
ax2.annotate(f"envelope $\\sim m^{{{a:.1f}}}$", xy=(2.2e4, 10**b * (2.2e4)**a * 2.6),
             color=AQUA, fontsize=10, rotation=-18)
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(60, vals.max() * 1.4)
ax2.set_ylim(0.6, freq.max() * 4)
ax2.set_xlabel("degeneracy $m$  (vectors sharing one norm value)")
ax2.set_ylabel("number of norm values with degeneracy $m$")
ax2.set_title("Norm degeneracy is quantized: vectors share norms in whole\n"
              "symmetry orbits ($|$orbit$| \\approx 512$ at $s=64$)",
              fontsize=12, color=INK, pad=10)
fig2.tight_layout()
fig2.savefig(HERE / "norm_zipf.png", bbox_inches="tight")
fig2.savefig(HERE / "norm_zipf.pdf", bbox_inches="tight")
print("zipf: uniques", len(mult), "max degeneracy", int(vals.max()), "-> saved viz/norm_zipf.png")
