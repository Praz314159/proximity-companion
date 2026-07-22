"""Map s=16 toward capacity: at two rates, sweep decodable radii to convergence
and track max list vs structural bucket, and whether the extremal word is
bucket-like (high e1 max-frac) or entropy-typical, as delta -> capacity."""
import vanish, json, time, math
from multiprocessing import Pool
from collections import Counter

P, S, NSEED, MAXFLIPS = 65537, 16, 100, 200
DOM = list(vanish.subgroup(P, S))
# (k, [t...]) ; t from near-Johnson down-list up toward the decodable capacity edge (t=k+1)
GRID = [(8, [12, 11, 10, 9]), (4, [8, 7, 6, 5])]

def petals_for(k, t): return max(1, (S - k + 1) // (t - k + 1))
def johnson(rho): return 1 - math.sqrt(rho)

def run_seed(a):
    k, t, pet, sd = a
    c, m, _ = vanish.optimize_pencil(P, DOM, k, t, pet, MAXFLIPS, sd)
    return c, len(m)

def struct_of(k, t, pet, argseed):
    c, m, _ = vanish.optimize_pencil(P, DOM, k, t, pet, MAXFLIPS, argseed)
    agr = [[DOM[i] for i in range(S) if m[j][i] == c[i]] for j in range(len(m))]
    e1 = Counter(sum(a) % P for a in agr); L = len(m)
    H = -sum((n/L)*math.log2(n/L) for n in e1.values()) if L else 0.0
    return round(H, 2), round(max(e1.values())/L, 2) if L else 0.0

if __name__ == "__main__":
    t0 = time.time(); rows = []
    print(f"{'rho':>5}{'delta':>7}{'Johns':>7}{'q':>3}{'maxL':>6}{'bucket':>7}{'ratio':>7}{'e1H':>6}{'maxfr':>6}  kind")
    for k, ts in GRID:
        rho = k / S; J = johnson(rho)
        for t in ts:
            pet = petals_for(k, t)
            with Pool(8) as pool:
                res = pool.map(run_seed, [(k, t, pet, sd) for sd in range(NSEED)])
            # argmax seed index
            ai = max(range(NSEED), key=lambda i: res[i][1]); maxL = res[ai][1]
            bucket = int(vanish.m_struct(S, t, t - k))
            H, mxfr = struct_of(k, t, pet, ai)
            delta = 1 - t / S; ratio = round(maxL / bucket, 1) if bucket else float('inf')
            kind = "bucket-like" if mxfr >= 0.7 else ("mixed" if mxfr >= 0.3 else "ENTROPY")
            beyond = "*" if delta > J else " "
            print(f"{rho:>5.3f}{delta:>7.3f}{J:>7.3f}{t-k:>3}{maxL:>6}{bucket:>7}{ratio:>7}{H:>6}{mxfr:>6}  {kind}{beyond}")
            rows.append(dict(rho=rho, delta=delta, johnson=round(J,3), q=t-k, maxL=maxL,
                             bucket=bucket, ratio=ratio, e1H=H, maxfr=mxfr, kind=kind, beyond_johnson=delta>J))
    print(f"\n(* = beyond Johnson)   {time.time()-t0:.1f}s")
    json.dump(rows, open("map_capacity.json", "w"), indent=1)
    print("dumped map_capacity.json")
