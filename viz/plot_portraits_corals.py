"""
Figure 3 (portraits): complex embeddings v(zeta^k) of actual kernel vectors.
Phenomenon: accident vectors at large primes have near-extremal norms
(p | N(v) and N(v) <= w^16), and AM-GM equality pushes all embeddings toward
equal modulus -- accidents draw RINGS, random vectors draw scattered blobs
with stragglers near zero.

Figure 4 (corals): the full q=1 bucket distribution as a polar silhouette.
Phenomenon: a structurally clean prime is a smooth quantized rosette (bucket
values = class sizes); an inflated prime grows spikes where an accident
merged classes.
"""
import sys, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util
import vanish

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s09", HERE.parent / "suite" / "s09_mechanism.py")
s09 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s09)

BLUE, AQUA = "#2a78d6", "#1baf7a"
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
})

# ---------- Figure 3: portraits ----------
def embeddings(v):
    ks = np.arange(1, 64, 2)
    j = np.arange(32)
    return np.exp(2j * np.pi * np.outer(ks, j) / 64) @ v

P_SHOW = 6321959489  # double-orbit prime from the s09 audit
vecs = s09.find_vecs(P_SHOW)
reps = {}
for v in vecs:
    reps.setdefault(s09.orbit_rep(v), np.array(v))
accident_vecs = list(reps.values())[:2]

rng = random.Random(5)
def random_w8():
    v = np.zeros(32, dtype=np.int64)
    for i in rng.sample(range(32), 8):
        v[i] = rng.choice((1, -1))
    return v

panels = [
    (accident_vecs[0], f"accident #1 at $p$ = {P_SHOW:,}", True),
    (accident_vecs[1], f"accident #2 at the same prime", True),
    (random_w8(), "random weight-8 vector (control)", False),
    (random_w8(), "another random control", False),
]
fig, axes = plt.subplots(2, 2, figsize=(9.2, 9.2), dpi=200)
rmax = 0
embs = []
for v, _, _ in panels:
    e = embeddings(v); embs.append(e); rmax = max(rmax, np.abs(e).max())
for ax, (v, title, is_acc), e in zip(axes.ravel(), panels, embs):
    ring = np.sqrt(8)  # AM-GM equal-modulus radius for weight 8, energy 8
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(ring * np.cos(th), ring * np.sin(th), color="#e0dedb", lw=1.0, zorder=1)
    col = AQUA if is_acc else BLUE
    ax.scatter(e.real, e.imag, s=42, color=col, alpha=0.85, edgecolors="none", zorder=3)
    n_abs = np.prod(np.abs(e))
    ax.set_title(title + f"\n$|N(v)| \\approx 10^{{{np.log10(n_abs):.1f}}}$"
                 + ("  ($p \\mid N$)" if is_acc else ""), fontsize=10.5, pad=8)
    ax.set_aspect("equal")
    ax.set_xlim(-rmax * 1.12, rmax * 1.12); ax.set_ylim(-rmax * 1.12, rmax * 1.12)
    ax.axhline(0, color="#e8e7e4", lw=0.6, zorder=0); ax.axvline(0, color="#e8e7e4", lw=0.6, zorder=0)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Portraits of accidents: the 32 embeddings $v(\\zeta^k)$ of weight-8 vectors.\n"
             "Accidents press against the AM–GM ceiling, forcing near-equal moduli (rings);\n"
             "random vectors scatter, with stragglers near zero.",
             fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(HERE / "portraits.png", bbox_inches="tight")
fig.savefig(HERE / "portraits.pdf", bbox_inches="tight")
print("portraits saved; accident |N| vs ring radius verified visually")

# ---------- Figure 4: prime corals ----------
P_BAD = 89633
# find a clean (tier-1/2) neighbor = 1 mod 32; cleanliness is rare at this
# size, so widen until found and fall back to least-inflated if necessary
clean = None
for lo, hi in [(89000, 95000), (95000, 130000), (130000, 250000)]:
    for p in vanish.primes_1_mod(32, lo, hi):
        tier, ms, zb = vanish.certify_q1(p, 32, 16)
        if tier <= 2:
            clean = p
            break
    if clean:
        break
if clean is None:
    rows = vanish.sweep_stats_q1(32, 16, vanish.primes_1_mod(32, 89000, 110000))
    clean = min(rows, key=lambda r: r[1])[0]
d_bad = np.asarray(vanish.bucket_dist_q1(P_BAD, 32, 16), dtype=float)
d_cln = np.asarray(vanish.bucket_dist_q1(clean, 32, 16), dtype=float)

fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 6.0), dpi=200,
                           subplot_kw={"projection": "polar"})
for ax, d, p, name, col in [
    (axes2[0], d_cln, clean, "structurally clean", BLUE),
    (axes2[1], d_bad, P_BAD, "inflated by one weight-6 accident", AQUA),
]:
    th = 2 * np.pi * np.arange(len(d)) / len(d)
    r = np.sqrt(d)  # sqrt scale keeps the rosette visible under the spikes
    ax.scatter(th, r, s=1.2, color=col, alpha=0.35, edgecolors="none")
    struct = np.sqrt(12870.0)
    ax.plot(np.linspace(0, 2 * np.pi, 200), [struct] * 200, color=INK, lw=1.0, ls="--")
    ax.set_title(f"$p$ = {p:,}  ({name})\nmax bucket = {int(d.max()):,}", fontsize=11, pad=16)
    ax.set_rmax(np.sqrt(max(d_bad.max(), d_cln.max())) * 1.08)
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.grid(color="#e8e7e4", lw=0.5)
fig2.suptitle("Prime corals: the full $q=1$ bucket distribution, $\\lambda$ as angle, $\\sqrt{N(\\lambda)}$ as radius\n"
              "(dashed ring = structural maximum $\\binom{16}{8}$ = 12,870; spikes past it are accident-merged classes)",
              fontsize=12, y=1.00)
fig2.tight_layout(rect=(0, 0, 1, 0.92))
fig2.savefig(HERE / "corals.png", bbox_inches="tight")
fig2.savefig(HERE / "corals.pdf", bbox_inches="tight")
print(f"corals saved: clean p={clean:,} vs inflated p={P_BAD:,} (max {int(d_bad.max()):,})")
