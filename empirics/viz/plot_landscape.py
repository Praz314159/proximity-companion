"""Figure set for the s=32 closure + toy phase transition (dataviz-skill styled).
Outputs notes/proximity_notes/figures/{anticorrelation,badset,toy_transition}.{pdf,png}
"""
import json
from math import comb, log2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vanish

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e4"
BLUE, AQUA = "#2a78d6", "#1baf7a"
SEQ = {4: "#1c5cab", 6: "#3987e5", 8: "#86b6ef", 10: "#cde2fb"}
FIGDIR = "/Users/prashanth/Desktop/Research/cryptography/notes/proximity_notes/figures"
import os; os.makedirs(FIGDIR, exist_ok=True)

def style(ax, xlab, ylab, title):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(xlab, color=INK2, fontsize=9)
    ax.set_ylabel(ylab, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left", pad=10)

def save(fig, name):
    fig.patch.set_facecolor(SURF)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", dpi=180, bbox_inches="tight",
                    facecolor=SURF)
    plt.close(fig)
    print("saved", name)

data = json.load(open("../data/badset_s32.json"))
nmax = {int(w): v for w, v in data["n_max_by_weight"].items()}
primes = {int(p): {int(w): c for w, c in wc.items()}
          for p, wc in data["primes"].items()}
CROSS = comb(32, 16) // comb(16, 8)          # 46,704
PMAX_BAD = max(primes)                        # 1,568,247,649

# --- F1: the anticorrelation law ------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ws = sorted(nmax)
ax.plot(ws, [w ** 8 for w in ws], ls="--", lw=1.6, color=INK2,
        label="Parseval bound $w^{8}$")
ax.plot(ws, [nmax[w] for w in ws], "-o", lw=2, ms=5.5, color=BLUE,
        label="measured $N_{\\max}(w)$", zorder=3)
ax.axhline(CROSS, color=INK2, lw=1, ls=":")
ax.axhspan(1, CROSS, color=GRID, alpha=0.45, zorder=0)
ax.text(1.1, CROSS * 1.6, "structural crossover $p^{*}$ = 46,704",
        fontsize=7.5, color=INK2)
ax.text(1.1, 8, "pigeonhole-only region:\norbits here never matter",
        fontsize=7.5, color=INK2)
ax.axhline(PMAX_BAD, color=BLUE, lw=1, ls=":")
ax.text(6.4, PMAX_BAD * 2.6, "largest bad prime 1,568,247,649", fontsize=7.5,
        color=BLUE)
ax.set_yscale("log"); ax.set_xticks(ws)
style(ax, "vector weight $w$", "maximum cyclotomic norm",
      "The anticorrelation law at $s=32$: big quanta cannot reach the structural regime")
ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
save(fig, "anticorrelation")

# --- F2: the complete bad set ----------------------------------------------
M0 = comb(16, 8)
def ratio(wc):
    infl = sum(c * comb(16 - w, (16 - w) // 2) for w, c in wc.items()
               if w % 2 == 0 and w <= 16)
    return 1.0 + infl / M0
fig, ax = plt.subplots(figsize=(6.4, 4.2))
xs_flat, ys_flat = [], []
groups = {4: [], 6: [], 8: [], 10: []}
for p, wc in primes.items():
    r = ratio(wc)
    if r <= 1.0:
        xs_flat.append(p); ys_flat.append(r); continue
    dom = min(w for w in wc if w % 2 == 0 and comb(16 - w, (16 - w) // 2) > 0)
    groups[min(dom, 10)].append((p, r))
ax.scatter(xs_flat, ys_flat, s=2.5, color=GRID, zorder=1)
for w in (10, 8, 6, 4):
    if groups[w]:
        xs, ys = zip(*groups[w])
        lbl = f"dominant weight {w}" if w < 10 else "dominant weight ≥ 10"
        ax.scatter(xs, ys, s=8, color=SEQ[w], label=lbl, zorder=3 + (10 - w))
ax.axvline(CROSS, color=INK2, lw=1, ls=":")
Q6 = 1 + 32 * comb(10, 5) / M0
ax.axhline(Q6, color=INK2, lw=0.8, ls="--", alpha=0.6)
ax.text(2.2e5, Q6 * 1.12, "one weight-6 orbit: ratio 1.63", fontsize=7.5, color=INK2)
ax.text(CROSS * 1.25, 2.5e3, "crossover $p^{*}$", fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.85, 1.6e4)
style(ax, "prime $p \\equiv 1 \\; (\\mathrm{mod}\\; 32)$",
      "predicted zero-bucket inflation (exact)",
      "The complete bad set at $s=32$, $q=1$: all 23,194 primes, zero-bucket inflation")
ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=INK2)
save(fig, "badset")

# --- F3: toy-protocol phase transition -------------------------------------
s, r = 16, 8
CL = 3281
ps = sorted({p for p in
             np.unique(np.geomspace(20, 4e6, 60).astype(int) // 16 * 16 + 1)
             if vanish.is_prime(int(p))})
occ = [(p, int((np.asarray(vanish.bucket_dist_q1(int(p), s, r)) > 0).sum()))
       for p in ps]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
grid = np.geomspace(17, 4e6, 400)
ax.plot(grid, np.minimum(1.0, CL / grid), lw=2, color=AQUA)
ax.text(3e4, 0.35, "theory: min(1, classes/$p$)", color="#0e7a54", fontsize=8)
ax.scatter(*zip(*[(p, o / p) for p, o in occ]), s=14, color=BLUE, zorder=3,
           label="measured occ($p$)/$p$ (exact)")
ax.axvline(CL, color=INK2, lw=1, ls=":")
ax.text(CL * 1.2, 1.02, "class count 3,281", fontsize=7.5, color=INK2)
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.1)
style(ax, "prime $p \\equiv 1\\;(\\mathrm{mod}\\;16)$",
      "exact soundness of the toy protocol",
      "Toy-protocol phase transition ($s=16$, $r=8$): broken until $p$ reaches the class count")
ax.legend(loc="center left", fontsize=8, frameon=False, labelcolor=INK2)
save(fig, "toy_transition")
