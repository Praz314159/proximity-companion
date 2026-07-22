"""
Figure 5 (residue sky): are bad primes equidistributed in residue classes?
For every admissible residue r mod 1155 = 3*5*7*11 (r coprime to 1155),
the deviation of the bad-prime density from uniform, in bands of log p.
Phenomenon sought: any arithmetic bias in WHICH primes can host accidents.
Null result = featureless static; banding = a discovery.

Figure 6 (resultant constellation): the co-divisibility network -- primes
joined when they divide a common norm N(v). Phenomenon: whether shared
norms weave the bad set into a connected fabric or leave arithmetic dust.
Built from a uniform sample of one GPU shard's norms.
"""
import json, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import vanish

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
BLUE, AQUA = "#2a78d6", "#1baf7a"
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
DIV = LinearSegmentedColormap.from_list("div", [AQUA, "#fcfcfb", BLUE])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.grid": False,
})

# ---------- Figure 5: residue sky ----------
M = 3 * 5 * 7 * 11
primes = np.fromfile(DATA / "badset_s64_w10.primes.bin", dtype="<u8")
logp = np.log10(primes.astype(np.float64))
res = (primes % M).astype(np.int64)
admissible = np.array([r for r in range(M) if np.gcd(r, M) == 1])
res_index = -np.ones(M, dtype=np.int64)
res_index[admissible] = np.arange(len(admissible))
ri = res_index[res]
ok = ri >= 0
nbands = 12
bands = np.linspace(logp.min(), logp.max() + 1e-9, nbands + 1)
bi = np.digitize(logp, bands) - 1
grid = np.zeros((nbands, len(admissible)))
np.add.at(grid, (bi[ok], ri[ok]), 1)
dev = np.zeros_like(grid)
for b in range(nbands):
    row = grid[b]
    if row.sum() > 10000:
        mean = row.mean()
        dev[b] = 100 * (row - mean) / mean
lim = np.percentile(np.abs(dev), 99)
fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
im = ax.pcolormesh(np.arange(len(admissible) + 1), bands, dev, cmap=DIV,
                   vmin=-lim, vmax=lim, rasterized=True)
ax.set_xlabel(f"admissible residue class mod {M} = 3·5·7·11  ({len(admissible)} classes, index order)")
ax.set_ylabel("$\\log_{10} p$ band")
ax.set_title("The residue sky: bad primes are equidistributed across residue classes\n"
             "(deviation from uniform density; featureless static = no arithmetic bias)",
             fontsize=12, pad=10)
cb = fig.colorbar(im, ax=ax, pad=0.012)
cb.set_label("deviation from band mean (%)", color=MUTED)
cb.outline.set_visible(False)
chi = float(((grid[3:] - grid[3:].mean(axis=1, keepdims=True))**2 / np.maximum(grid[3:].mean(axis=1, keepdims=True), 1)).sum())
dof = (nbands - 3) * (len(admissible) - 1)
ax.annotate(f"$\\chi^2$/dof = {chi/dof:.3f} over populated bands", xy=(0.02, 0.04),
            xycoords="axes fraction", fontsize=9.5, color=MUTED, style="italic")
fig.tight_layout()
fig.savefig(HERE / "residue_sky.png", bbox_inches="tight")
fig.savefig(HERE / "residue_sky.pdf", bbox_inches="tight")
print(f"sky: chi2/dof = {chi/dof:.3f} (1.0 = perfect equidistribution noise)")

# ---------- Figure 6: resultant constellation ----------
with open(DATA / "w10_shard0.json") as f:
    table = json.load(f)
keys = list(table.keys())
del table
random.seed(11)
sample = random.sample(keys, 60000)
adj = {}
edges = []
for kstr in sample:
    n = int(kstr)
    if n <= 1 or n >= (1 << 62):
        continue
    ps = sorted({q for q in vanish.factor(n) if q > 64 and (q - 1) % 64 == 0})
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            edges.append((ps[i], ps[j]))
            adj.setdefault(ps[i], set()).add(ps[j])
            adj.setdefault(ps[j], set()).add(ps[i])
print(f"constellation sample: {len(adj):,} primes, {len(edges):,} edges")

import networkx as nx
G = nx.Graph(edges)
comps = sorted(nx.connected_components(G), key=len, reverse=True)
giant = G.subgraph(comps[0])
print(f"components: {len(comps):,}; giant = {len(giant):,} nodes "
      f"({100*len(giant)/max(len(G),1):.1f}%)")
fig2, (axg, axd) = plt.subplots(1, 2, figsize=(12.4, 5.8), dpi=200,
                                gridspec_kw={"width_ratios": [1.35, 1]})
sub = giant if len(giant) <= 4000 else G.subgraph(list(giant.nodes)[:4000])
pos = nx.spring_layout(sub, seed=3, k=0.06, iterations=60)
xy = np.array([pos[v] for v in sub.nodes])
deg = np.array([sub.degree(v) for v in sub.nodes], dtype=float)
for (u, v) in sub.edges:
    axg.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
             color=BLUE, lw=0.25, alpha=0.25, zorder=1)
axg.scatter(xy[:, 0], xy[:, 1], s=2 + 2.2 * deg, c=np.log10(
    np.array([v for v in sub.nodes], dtype=float)), cmap="viridis",
    alpha=0.85, edgecolors="none", zorder=2)
axg.set_title(f"largest component ({len(sub):,} primes shown; color = $\\log_{{10}} p$)",
              fontsize=10.5)
axg.set_xticks([]); axg.set_yticks([])
for s_ in axg.spines.values():
    s_.set_visible(False)
dv, dc = np.unique([d for _, d in G.degree], return_counts=True)
axd.scatter(dv, dc, s=16, color=BLUE, alpha=0.8, edgecolors="none")
axd.set_xscale("log"); axd.set_yscale("log")
axd.set_xlabel("degree (co-divisor partners)")
axd.set_ylabel("number of primes")
axd.set_title("degree distribution", fontsize=10.5)
axd.grid(color="#e8e7e4", lw=0.5)
fig2.suptitle("The resultant constellation: primes joined when they divide a common norm $N(v)$\n"
              f"(60k-norm sample: {len(adj):,} primes, {len(edges):,} edges, "
              f"giant component = {100*len(giant)/max(len(G),1):.0f}%)",
              fontsize=12, y=1.00)
fig2.tight_layout(rect=(0, 0, 1, 0.92))
fig2.savefig(HERE / "constellation.png", bbox_inches="tight")
fig2.savefig(HERE / "constellation.pdf", bbox_inches="tight")
print("figures saved")
