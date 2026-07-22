"""L2 slice statistics + the K-ladder.

Part 1 (L2): re-run the trajectory grid recording, per ACCEPTED flip:
    L            current list size
    survivors    members surviving the flip (= L - carry loss)
    recruits     boundary members pulled in (the plurality slice R*)
    growth       L_next / L
    exact_t      fraction of list at agreement exactly t
  and compare the growth factor to the two candidate laws:
    n/(n-t)      the L1b carry-bound inverse (descent-saturation law)
    1 + t/n      the naive mean-shell slice

Part 2 (K-ladder): measure the carrying capacity along the L1a recursion
    K(n-i, k-i, t-i),  i = 0, 1, 2, ...
  by convergent greedy from multiple pencil seeds on shrinking domains.
  L1a gives  K(n,k,t) <= (n/t) K(n-1,k-1,t-1)  unconditionally; measured
  ratios locate where the recursion is tight (self-similar extremizers)
  and where slack enters.

Output: l2_slices.json + printed summary.
"""
import json

import numpy as np
import vanish
import trajectories as T


def greedy_with_slices(p, dom, k, t, seed_word, max_flips=500):
    """T.greedy_traj plus survivor/recruit decomposition of each accepted flip."""
    n = len(dom)
    w = list(seed_word)
    relaxed = max(t - 1, k)
    flips = []
    final = None
    for _ in range(max_flips):
        pool = vanish.list_decode(p, dom, k, w, relaxed)
        P = np.array(pool, dtype=np.int64).reshape(len(pool), n)
        wv = np.array(w, dtype=np.int64)
        ag = (P == wv[None, :]).sum(axis=1)
        L = int((ag >= t).sum())
        exact_t = int((ag == t).sum())
        # best flip (same scoring as trajectories.py)
        best = None
        hi = int((ag >= t + 1).sum() + (ag == t).sum())
        rows_t, rows_b = P[ag == t], P[ag == t - 1]
        for x in range(n):
            base = hi - int((rows_t[:, x] == wv[x]).sum())
            if len(rows_b) == 0:
                continue
            col = rows_b[:, x]
            col = col[col != wv[x]]
            if len(col) == 0:
                continue
            vals, counts = np.unique(col, return_counts=True)
            j = int(counts.argmax())
            nl = base + int(counts[j])
            if best is None or nl > best[2]:
                best = (x, int(vals[j]), nl, base, int(counts[j]))
        if best is not None and best[2] > L:
            x, v, nl, survivors, recruits = best
            flips.append(dict(L=L, exact_t=exact_t, survivors=survivors,
                              recruits=recruits, L_next=nl,
                              growth=round(nl / L, 3) if L else None))
            w[x] = v
        else:
            final = dict(L=L, exact_t=exact_t)
            break
    return w, flips, final


def run_l2(p, s):
    dom = list(vanish.subgroup(p, s))
    cells = [(7, 8, 16), (8, 9, 10)]   # (k, t, nseeds)
    out = []
    for k, t, nseeds in cells:
        petals = max(1, (s - k + 1) // (t - k + 1))
        n_nt = s / (s - t)
        one_tn = 1 + t / s
        growths = []
        surv_fr, rec_fr, exact_fr = [], [], []
        for i in range(nseeds):
            sw = T.pencil_seed(p, dom, k, petals, np.random.default_rng(i))
            w, flips, final = greedy_with_slices(p, dom, k, t, sw)
            for f in flips:
                if f["L"] >= 20:      # late phase (past seed noise)
                    growths.append(f["growth"])
                    surv_fr.append(f["survivors"] / f["L"])
                    rec_fr.append(f["recruits"] / f["L"])
                    exact_fr.append(f["exact_t"] / f["L"])
            out.append(dict(cell=f"k{k}t{t}", seed=i, flips=flips, final=final))
        g = np.array(growths)
        print(f"cell k{k}t{t} (n={s}): late-phase flips={len(g)}")
        print(f"  growth factor:  mean {g.mean():.3f}  median {np.median(g):.3f} "
              f" [p10 {np.percentile(g,10):.2f}, p90 {np.percentile(g,90):.2f}]")
        print(f"  candidate laws: n/(n-t) = {n_nt:.3f}   1 + t/n = {one_tn:.3f}")
        print(f"  survivors/L:    mean {np.mean(surv_fr):.3f}   "
              f"(carry-bound floor 1 - t/n = {1 - t/s:.3f})")
        print(f"  recruits/L:     mean {np.mean(rec_fr):.3f}")
        print(f"  exact-t frac:   mean {np.mean(exact_fr):.4f}")
    return out


def run_kladder(p, s, k0, t0, nseeds=8):
    """Measure K(n-i, k-i, t-i) by convergent greedy, i = 0..k0-2."""
    dom_full = list(vanish.subgroup(p, s))
    print(f"\nK-ladder from (n={s}, k={k0}, t={t0}), unconditional rung bound "
          f"K <= (n/t) K':")
    rows = []
    prevK = None
    for i in range(k0 - 1):
        n, k, t = s - i, k0 - i, t0 - i
        dom = dom_full[i:]          # drop i points (any distinct subset works)
        petals = max(1, (n - k + 1) // (t - k + 1))
        best = 0
        for sd in range(nseeds):
            sw = T.pencil_seed(p, dom, k, petals, np.random.default_rng(200 + sd))
            w, steps = T.greedy_traj(p, dom, k, t, sw)
            best = max(best, steps[-1]["L"])
        import math
        classical = math.comb(n, k) // math.comb(t, k)
        row = dict(n=n, k=k, t=t, K=best, classical=classical)
        if prevK is not None:
            row["rung_ratio"] = round(prevK / best, 4)
            row["rung_bound"] = round((n + 1) / (t + 1), 4)
        rows.append(row)
        rb = (f"  ratio K(i-1)/K(i) = {row.get('rung_ratio', '')} "
              f"(bound (n+1)/(t+1) = {row.get('rung_bound', '')})"
              if prevK is not None else "")
        print(f"  ({n},{k},{t}): K >= {best}  [classical bound {classical}]{rb}")
        prevK = best
    return rows


if __name__ == "__main__":
    p, s = 65537, 16
    l2 = run_l2(p, s)
    ladder = run_kladder(p, s, 7, 8)
    ladder2 = run_kladder(p, s, 8, 9)
    with open("l2_slices.json", "w") as f:
        json.dump(dict(l2=l2, ladder_k7t8=ladder, ladder_k8t9=ladder2), f)
    print("\nwrote l2_slices.json")
