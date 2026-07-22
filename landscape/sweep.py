"""Parameter-sweep harness: over a (rate x radius) grid at s=16, run each cell
to CONVERGENCE (greedy local maxima), compare the max found to the structural
bucket m_struct, and measure saturation of distinct converged maxima."""
import vanish, json, time, math
from multiprocessing import Pool
from collections import Counter

P, S = 65537, 16
NSEED, MAXFLIPS = 150, 200
DOM = list(vanish.subgroup(P, S))

CELLS = [  # (k, t, note)
    (7, 8,  "antipodal r=8 (ref)"),
    (8, 9,  "rate 1/2"),
    (8, 10, "rate 1/2"),
    (6, 8,  "rate 3/8"),
    (4, 6,  "rate 1/4"),
    (4, 7,  "rate 1/4"),
]

def petals_for(k, t): return max(1, (S - k + 1) // (t - k + 1))

def run_seed(a):
    k, t, petals, seed = a
    center, members, _ = vanish.optimize_pencil(P, DOM, k, t, petals, MAXFLIPS, seed)
    return seed, center, len(members)

def canon(c):
    best = None
    for sh in range(S):
        rot = c[sh:] + c[:sh]
        fnz = next((v for v in rot if v), None)
        norm = tuple(rot) if fnz is None else tuple((v * pow(fnz, P - 2, P)) % P for v in rot)
        if best is None or norm < best: best = norm
    return best

def structure_of(k, t, petals, seed):
    center, members, _ = vanish.optimize_pencil(P, DOM, k, t, petals, MAXFLIPS, seed)
    agr = [[DOM[i] for i in range(S) if members[j][i] == center[i]] for j in range(len(members))]
    e1 = Counter(sum(a) % P for a in agr); L = len(members)
    H = -sum((n/L)*math.log2(n/L) for n in e1.values()) if L else 0.0
    return round(H, 2), round(max(e1.values())/L, 2) if L else 0.0

if __name__ == "__main__":
    t0 = time.time()
    print(f"{'cell':<20}{'rho':>6}{'delta':>7}{'q':>3}{'petals':>7}{'maxL':>6}{'bucket':>7}{'beat':>6}{'e1H':>6}{'mxfr':>6}{'distinct/N':>12}")
    rows = []
    for k, t, note in CELLS:
        pet = petals_for(k, t)
        with Pool(8) as pool:
            res = pool.map(run_seed, [(k, t, pet, sd) for sd in range(NSEED)])
        Ls = [L for _, _, L in res]
        argmax = max(res, key=lambda r: r[2])
        maxL = argmax[2]
        bucket = vanish.m_struct(S, t, t - k)          # structural ladder max at (r=t, q=t-k)
        distinct = len({canon(c) for _, c, _ in res})
        H, mxfr = structure_of(k, t, pet, argmax[0])
        rho, delta = k / S, 1 - t / S
        beat = "YES" if maxL > bucket else "-"
        print(f"{note:<20}{rho:>6.3f}{delta:>7.3f}{t-k:>3}{pet:>7}{maxL:>6}{bucket:>7}{beat:>6}{H:>6}{mxfr:>6}{distinct:>7}/{NSEED}")
        rows.append(dict(k=k, t=t, note=note, rho=rho, delta=delta, q=t-k, petals=pet,
                         maxL=maxL, bucket=int(bucket), beat=maxL > bucket, e1H=H, maxfr=mxfr,
                         distinct=distinct, nseed=NSEED, size_hist=dict(sorted(Counter(Ls).items()))))
    print(f"\n{time.time()-t0:.1f}s")
    json.dump(rows, open("sweep_s16.json", "w"), indent=1)
    print("dumped sweep_s16.json")
