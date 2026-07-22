"""The bucket conjecture as one picture: the hinge curve at s=32, q=1."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vanish
from math import comb

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e4"
BLUE, AQUA, RED = "#2a78d6", "#1baf7a", "#e34948"
M0, CS = comb(16, 8), comb(32, 16)
FIG = "/Users/prashanth/Desktop/Research/cryptography/notes/proximity_notes/figures"

rows = vanish.sweep_stats_q1(32, 16, vanish.primes_1_mod(32, 33, 300000))
ps = np.array([r[0] for r in rows], float)
mx = np.array([r[1] for r in rows], float)

fig, ax = plt.subplots(figsize=(7.4, 4.6))
grid = np.geomspace(80, 2e10, 500)
hinge = np.maximum(M0, CS / grid)
ax.plot(grid, hinge, lw=2.4, color=AQUA, zorder=2)
ax.scatter(ps, mx, s=5, color=BLUE, alpha=0.6, zorder=3,
           label="measured max bucket (1,622 primes, exact)")
# regimes
cross = CS / M0
ax.axvspan(80, 2000, color=GRID, alpha=0.5, zorder=0)
ax.axvspan(2.31e9, 2e10, color=GRID, alpha=0.5, zorder=0)
ax.axvline(cross, color=INK2, lw=1, ls=":")
ax.axvline(2.31e9, color=INK2, lw=1, ls=":")
ax.text(200, 3.5e7, "small fields:\nPROVEN\n(flat spectrum)\nbucket = pigeonhole",
        fontsize=8, color=INK2)
ax.text(1.5e5, 2.5e6, "middle regime: the OPEN zone at large $s$\n"
        "(at $s$=32: closed by enumeration — dots verified exactly;\n"
        "worst excursion above hinge: ×1.594)", fontsize=8, color=INK2)
ax.text(2.5e9, 1.1e6, "large fields:\nPROVEN (norms)\nbucket = structural,\n"
        "accidents impossible", fontsize=8, color=INK2)
ax.text(1.1e4, 6e3, "pigeonhole  $\\binom{s}{r}/p$", fontsize=9, color="#0e7a54",
        rotation=-31)
ax.text(2e8, 1.6e4, "structural  $M_{struct}$ = 12,870", fontsize=9,
        color="#0e7a54")
ax.annotate("the hinge = the conjecture:\ntruth never exceeds\nmax(structural, pigeonhole) × poly",
            xy=(cross, M0 * 1.3), xytext=(2.5e6, 3e5), fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(80, 2e10); ax.set_ylim(2e3, 1.5e8)
ax.set_facecolor(SURF); fig.patch.set_facecolor(SURF)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.tick_params(colors=INK2, labelsize=8)
ax.set_xlabel("field size $p$", color=INK2, fontsize=9)
ax.set_ylabel("max bucket = max list of the extremal word", color=INK2, fontsize=9)
ax.set_title("The bucket conjecture at $s=32$, $q=1$: reality hugs the hinge",
             color=INK, fontsize=10.5, loc="left", pad=10)
ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=INK2)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG}/conjecture_hinge.{ext}", dpi=180, bbox_inches="tight",
                facecolor=SURF)
print("saved")
