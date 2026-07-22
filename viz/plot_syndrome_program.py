"""Figures for the syndrome/top-cut program (2026-07-22).

Outputs PDF (for the streamlined notes) + PNG (for the artifact) per figure.
Style: dataviz reference palette (blue = subject, orange = comparison/jumps,
grays recessive), thin marks, direct labels, no chartjunk. All values are
certified/measured (provenance in comments per figure).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#1c1e21", "#5a6067", "#e5e8eb"
SEQ = LinearSegmentedColormap.from_list(
    "seqblue", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "text.color": INK, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
DATA = json.load(open("figure_data.json"))
OUT = "/Users/prashanth/Dev/Research/cryptography/notes/proximity_notes/streamlined_notes/figures/"


def clean(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=3)


def save(fig, name):
    fig.savefig(OUT + name + ".pdf")
    fig.savefig(OUT + name + ".png", dpi=220)
    plt.close(fig)
    print("wrote", name)


# ---- F1: the fold tower (n-scaling, both channels exactly flat) ----------
# 810->810 (32,14,16)@KB; 18->18 (32,14,18)@65537; ladder 7->7. Measured.
def f1():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = [0, 1]
    series = [("fiber-rich channel (fold-ladder word)", [810, 810], BLUE),
              ("mixed channel (the 18-word)", [18, 18], ORANGE),
              ("pure ladder value", [7, 7], "#9aa1a8")]
    for name, ys, c in series:
        ax.plot(x, ys, "-o", color=c, lw=1.6, ms=5.5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.annotate(name, (1.04, ys[1]), color=c, fontsize=8, va="center",
                    annotation_clip=False)
        ax.annotate(str(ys[0]), (-0.06, ys[0]), color=c, fontsize=8,
                    ha="right", va="center", annotation_clip=False)
    ax.annotate("", xy=(0.5, 18), xytext=(0.5, 7),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7))
    ax.text(0.53, 11.2, "×2.6 — scale-invariant", color=INK2, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(4, 2000)
    ax.set_xlim(-0.35, 1.05)
    ax.set_xticks(x, ["s = 16\n(the folded cells)", "s = 32\n(composed words, exact decode)"])
    ax.set_ylabel("codeword count L")
    clean(ax)
    save(fig, "fold_tower")


# ---- F2: fiber portraits — why the top bucket wins ----------------------
def f2():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    e8 = DATA["e8_fibers"]
    axes[0].bar(range(16), e8, color=BLUE, width=0.72, zorder=3)
    axes[0].set_title("$e_8(\\bar S)$ — values in $\\mu_{16}$", fontsize=9,
                      color=INK, pad=8)
    axes[0].annotate("max 810", (int(np.argmax(e8)), 810), (2.1, 862),
                     color=BLUE, fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    axes[0].set_xlabel("16 fibers, each ≈ C(16,8)/16")
    axes[0].set_ylabel("subsets per fiber")
    e1 = DATA["e1_fibers_sorted"]
    axes[1].fill_between(range(len(e1)), e1, color=ORANGE, lw=0, zorder=3)
    axes[1].set_title("$e_1(\\bar S)$ — values in $\\mathbb{F}_p$",
                      fontsize=9, color=INK, pad=8)
    axes[1].annotate(f"max 70;  {DATA['e1_distinct']:,} distinct values",
                     (8, 70), (55, 230), color=ORANGE, fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    axes[1].set_xlabel(f"fibers, sorted (first {len(e1)} shown)")
    for ax in axes:
        clean(ax)
    axes[0].set_ylim(0, 900)
    save(fig, "fiber_portraits")


# ---- F3: the cut spectrum — cut row collapsing to the L row -------------
def f3():
    fig, ax = plt.subplots(figsize=(6.2, 2.1))
    Y_CUT, Y_L = 1.0, 0.0
    clean_fams = [(70, "additive"), (266, "$e_4$"), (810, "top")]
    carriers = [(698, 204, "ratio"), (1336, 50, None), (3074, 72, None),
                (6435, 1, None)]
    ax.axvspan(0.1, 0.35, color=GRID, zorder=0)
    ax.text(0.19, 0.5, "volume\nfloor\n≈ 0.2", fontsize=7, color=INK2,
            ha="center", va="center", linespacing=1.2)
    for v, lab in clean_fams:
        ax.plot([v, v], [Y_L, Y_CUT], color=BLUE, lw=1.8,
                solid_capstyle="round", zorder=3)
        ax.plot(v, Y_L, "o", ms=5, color=BLUE, mec="white", mew=0.8, zorder=4)
        ax.annotate(f"{lab} {v}", (v, Y_CUT), (0, 6), textcoords="offset points",
                    ha="center", fontsize=7.5, color=BLUE)

    for cut, L, lab in carriers:
        ax.plot([cut, L], [Y_CUT, Y_L], color=ORANGE, lw=1.3, alpha=0.85,
                solid_capstyle="round", zorder=2)
        ax.plot(cut, Y_CUT, "o", ms=5, color=ORANGE, mec="white", mew=0.8,
                zorder=4)
        ax.plot(L, Y_L, "o", ms=5, mfc="white", mec=ORANGE, mew=1.3, zorder=4)
        head = f"{lab} {cut}" if lab else str(cut)
        dy = 16 if cut == 698 else 6
        if cut == 1336:
            ax.annotate(head, (cut, Y_CUT), (7, -11), textcoords="offset points",
                        ha="left", va="top", fontsize=7.5, color=ORANGE)
        else:
            ax.annotate(head, (cut, Y_CUT), (0, dy), textcoords="offset points",
                        ha="center", fontsize=7.5, color=ORANGE)
        ax.annotate(str(L), (L, Y_L), (0, -13), textcoords="offset points",
                    ha="center", fontsize=7.5, color=ORANGE)
    ax.text(0.02, 1.0, "raw cut", transform=ax.get_yaxis_transform(),
            fontsize=8, color=INK2, va="center", ha="left")
    ax.text(0.02, 0.0, "codewords L", transform=ax.get_yaxis_transform(),
            fontsize=8, color=INK2, va="center", ha="left")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 12000)
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks([])
    ax.set_xlabel("count (log scale)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)
    save(fig, "cut_spectrum")


# ---- F4: the real ratio plane -------------------------------------------
def f4():
    pts = np.array(DATA["plane_points"])
    p = DATA["plane_line"]["p"]
    c0, a = DATA["plane_line"]["coeffs"][0], DATA["plane_line"]["coeffs"][1]
    fig, ax = plt.subplots(figsize=(4.1, 3.9))
    ones = pts[pts[:, 2] == 1]
    rich = pts[pts[:, 2] > 1]
    ax.scatter(ones[:, 0], ones[:, 1], s=0.8, color="#dfe6ee", marker="s",
               lw=0, zorder=1)
    order = np.argsort(rich[:, 2])
    sc = ax.scatter(rich[order, 0], rich[order, 1], c=rich[order, 2], s=3.2,
                    marker="s", cmap=SEQ, norm=LogNorm(vmin=2, vmax=64),
                    lw=0, zorder=3)
    xs = np.arange(p)
    ys = (a * xs + c0) % p
    brk = np.where(np.abs(np.diff(ys)) > p // 2)[0] + 1
    for seg_x, seg_y in zip(np.split(xs, brk), np.split(ys, brk)):
        if len(seg_x) > 1:
            ax.plot(seg_x, seg_y, color=ORANGE, lw=0.9, alpha=0.8, zorder=4,
                    solid_capstyle="round")
    ax.set_xlim(-3, p + 2)
    ax.set_ylim(-3, p + 2)
    ax.set_aspect("equal")
    ax.set_xlabel("$u = e_2/e_1$")
    ax.set_ylabel("$v = e_6/e_1$")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03, ticks=[2, 8, 32, 64])
    cb.ax.set_yticklabels(["2", "8", "32", "64"])
    cb.set_label("fiber mass (mass-1 fibers in light gray)", fontsize=7.5)
    cb.outline.set_visible(False)
    ax.text(158, 108, "extremal line — mass 628 (the ratio family)",
            color=ORANGE, fontsize=7.5, rotation=-45,
            rotation_mode="anchor", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                      alpha=0.75), zorder=5)
    clean(ax, ygrid=False)
    save(fig, "ratio_plane")


# ---- F5: certified maxima by stratum ------------------------------------
def f5():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(4)
    cuts = [810, 698, 3074, 3074]
    Ls = [810, 204, 72, 72]
    for i in range(4):
        ax.plot([x[i], x[i]], [Ls[i], cuts[i]], color=GRID, lw=1.4, zorder=2)
    ax.plot(x, cuts, "o", color=ORANGE, ms=6, markeredgecolor="white",
            markeredgewidth=0.8, zorder=3, label="max raw cut")
    ax.plot(x, Ls, "o", color=BLUE, ms=6, markeredgecolor="white",
            markeredgewidth=0.8, zorder=4, label="that word, decoded: L")
    for i in range(4):
        ax.annotate(str(cuts[i]), (x[i], cuts[i]), (0, 7), color=ORANGE,
                    textcoords="offset points", ha="center", fontsize=7.5)
        ax.annotate(str(Ls[i]), (x[i], Ls[i]), (0, -13), color=BLUE,
                    textcoords="offset points", ha="center", fontsize=7.5)
    ax.axhline(810, color=BLUE, lw=0.8, ls=(0, (4, 3)), alpha=0.55, zorder=1)
    ax.text(3.42, 880, "810 — the top word", color=BLUE, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(40, 6000)
    ax.set_xticks(x, ["|supp| = 2", "3", "4", "5"])
    ax.set_xlim(-0.5, 4.2)
    ax.set_xlabel("syndrome support size (certified stratum)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", handletextpad=0.3)
    clean(ax)
    save(fig, "strata_staircase")


# ---- F6: the off-rung sawtooth ------------------------------------------
def f6():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.2), sharey=True,
                             gridspec_kw=dict(wspace=0.1))
    for ax, ts, Ls, lab in [
        (axes[0], [8, 9, 10, 11, 12], [810, 18, 7, 1, 1], "(s, k) = (16, 7)"),
        (axes[1], [16, 18, 20], [810, 18, 7], "(s, k) = (32, 14) — composed words"),
    ]:
        ax.plot(ts, Ls, "-o", color=BLUE, lw=1.4, ms=5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        for t, L in zip(ts, Ls):
            ax.annotate(str(L), (t, L), (0, 7), textcoords="offset points",
                        ha="center", fontsize=7.5, color=BLUE)
        ax.set_title(lab, fontsize=8.5, color=INK, pad=8)
        ax.set_xlabel("agreement t")
        ax.set_xticks(ts)
        clean(ax)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.6, 3000)
    axes[0].set_ylabel("max known L")
    save(fig, "offrung_sawtooth")


# ---- F7: accident immunity slopes ---------------------------------------
def f7():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = [("top (μ-valued)", 810, 810, BLUE),
            ("$e_4$ family", 266, 298, ORANGE),
            ("additive", 70, 198, ORANGE)]
    for name, a, b, c in rows:
        ax.plot([0, 1], [a, b], "-o", color=c, lw=1.5, ms=5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.annotate(f"{name}  {a}", (-0.06, a), color=c, fontsize=8,
                    ha="right", va="center", annotation_clip=False)
        ax.annotate(str(b), (1.05, b), color=c, fontsize=8, va="center",
                    annotation_clip=False)
    ax.set_yscale("log")
    ax.set_ylim(50, 1200)
    ax.set_xlim(-0.1, 1.1)
    ax.set_xticks([0, 1], ["clean prime", "p = 97 (worst accident)"])
    ax.set_yticks([])
    ax.minorticks_off()
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    save(fig, "immunity_slopes")


if __name__ == "__main__":
    f1(); f2(); f3(); f4(); f5(); f6(); f7()
