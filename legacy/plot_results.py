"""
Figure summarizing the useful-family findings (README F2-F5).
Panel A: the quantized ladder at s=16, r=8 (verified points vs the law).
Panel B: the hyperbola invariant -- achievable (deficit, list-size) points vs the cap.
Panel C: finite-field accidents at q=1 (max bucket vs prime, exp2/exp2b data).
"""

import sys
from math import comb, log2, ceil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# palette / chrome (validated reference palette, light mode)
BLUE, RED = "#2a78d6", "#e34948"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, SURF = "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10.5,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF,
})

fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16.5, 5.0))
fig.subplots_adjust(left=0.05, right=0.985, top=0.78, bottom=0.14, wspace=0.26)

# ---------------- Panel A: quantized ladder (s=16, r=8) ----------------------
s, r = 16, 8
law = lambda q: (lambda t: comb(s // 2**t, r // 2**t))(ceil(log2(q + 1)) if q else 0)
qs = list(range(0, 8))
vals = [log2(law(q)) for q in qs]
verified = {q: log2(law(q)) for q in range(0, 6)}   # exhaustively verified (exp3)

# naive expectation: each pinned coefficient costs the same constant factor
naive = [vals[0] - q * (vals[0] - vals[1]) for q in qs]

axA.step(qs + [8], vals + [vals[-1]], where="post", color=BLUE, lw=2, zorder=3)
axA.plot(list(verified), list(verified.values()), "o", color=BLUE, ms=8, zorder=4,
         markeredgecolor=SURF, markeredgewidth=1.5)
axA.plot(qs[:4], naive[:4], "--", color=MUTED, lw=1.6, zorder=2)
axA.text(1.55, 10.6, "if every pinned coefficient\ncost the same factor",
         color=INK2, fontsize=9, ha="left")
axA.text(0.15, vals[0] - 1.1, "no pinning", color=INK2, fontsize=9)
axA.text(4.4, 4.1, "pinning $e_2$ (or $e_4..e_7$) adds\nno constraint beyond the\n"
         "previous power-of-two level", color=INK2, fontsize=9, ha="left")
for xm, y, lbl in [(1.6, 6.7, "pairs ($\\mu_2$)"), (3.0, 3.0, "quads ($\\mu_4$)"),
                   (6.0, 1.4, "octets ($\\mu_8$)")]:
    axA.text(xm, y, lbl, color=BLUE, fontsize=9, ha="center", va="bottom")
axA.set_xlabel("q  =  number of pinned top coefficients ($e_1, ..., e_q$)")
axA.set_ylabel("log$_2$ (largest family)  =  bits of list size")
axA.set_title("A.  The ladder is quantized at powers of two\n"
              "largest structural family at s = 16, r = 8\n"
              "(dots = machine-verified maxima)", fontsize=11, loc="left")
axA.set_xlim(-0.3, 8)
axA.set_ylim(0, 15)
axA.set_xticks(qs)

# ---------------- Panel B: hyperbola invariant --------------------------------
# achievable ladder points depend only on the block count s / 2^t
# (rate ~ 1/2: r = s/2, deficit 2^t/s, list C(s/2^t, s/2^(t+1)))
ss = 4096
pts = []
t = 0
while ss // 2**t >= 4:
    pts.append((2**t / ss, log2(comb(ss // 2**t, ss // 2**(t + 1)))))
    t += 1
xs, ys = zip(*pts)
axB.plot(xs, ys, "o-", color=BLUE, lw=1.6, ms=7, markeredgecolor=SURF,
         markeredgewidth=1.2, zorder=3)
axB.text(1.6e-4, 3.5, "achievable ladder points\n(same for every s — only the\n"
         "block count $s/2^t$ matters)", color=BLUE, fontsize=9.5)

xx = [1.1e-4 * 1.25**i for i in range(42)]
axB.plot(xx, [1 / x for x in xx], "--", color=RED, lw=2, zorder=2)
axB.text(6.5e-3, 320, "the cap:\ndeficit × bits = 1", color=RED, fontsize=10,
         ha="left")
axB.axhline(128, color=MUTED, lw=1.2, ls=":")
axB.text(0.55, 165, "2$^{128}$-size lists: only within 1/128 of capacity",
         color=INK2, fontsize=9, ha="right")
axB.set_xscale("log")
axB.set_yscale("log")
axB.set_xlim(1.2e-4, 0.7)
axB.set_ylim(0.9, 3e4)
axB.set_xlabel("radius deficit below capacity   (log scale)")
axB.set_ylabel("bits of list size   (log scale)")
axB.set_title("B.  One conserved budget caps the framework\n"
              "every ladder point obeys  deficit × bits ≤ 1\n"
              "(rate ≈ 1/2 shown)", fontsize=11, loc="left")

# ---------------- Panel C: finite-field accidents (exp2 / exp2b data) --------
data = [(17, 758), (97, 198), (113, 120), (193, 102), (241, 70), (257, 70),
        (337, 70), (353, 102), (401, 70), (433, 70), (449, 70), (577, 102),
        (593, 70), (641, 70)]
for i, (p, mx) in enumerate(data):
    c = RED if mx > 70 else BLUE
    axC.vlines(i, 0, mx, color=c, lw=2)
    axC.plot(i, mx, "o", color=c, ms=8, markeredgecolor=SURF, markeredgewidth=1.2)
    if mx > 70:
        axC.text(i, mx * 1.18, str(mx), ha="center", color=INK2, fontsize=9)
axC.axhline(70, color=INK2, lw=1.3, ls="--")
axC.text(13.4, 76, "structural cap = 70 (antipodal family)", color=INK2,
         fontsize=9.5, ha="right", va="bottom")
axC.plot([], [], "o", color=BLUE, label="at the structural cap")
axC.plot([], [], "o", color=RED, label="inflated (short ideal vector)")
axC.set_xticks(range(len(data)), [str(p) for p, _ in data], rotation=45, fontsize=9)
axC.set_yscale("log")
axC.set_yticks([70, 100, 200, 400, 800], ["70", "100", "200", "400", "800"])
axC.set_xlabel("prime p  (field $\\mathbb{F}_p$, ordered by size)")
axC.set_ylabel("largest same-sum family (log scale)")
axC.set_title("C.  Some primes have accidentally larger lists\n"
              "max q=1 bucket at s = 16, r = 8; every value\n"
              "exactly predicted by ideal short vectors", fontsize=11, loc="left")
axC.legend(frameon=False, loc="upper right", fontsize=9.5)
axC.set_ylim(52, 1300)

fig.suptitle("How far can 'useful family' constructions push Reed–Solomon list-size "
             "lower bounds on smooth (power-of-two) domains?",
             fontsize=13.5, x=0.05, ha="left", color=INK, fontweight="bold")

out = sys.argv[1] if len(sys.argv) > 1 else "results_figure.png"
fig.savefig(out, dpi=160, facecolor=SURF)
print("saved", out)
