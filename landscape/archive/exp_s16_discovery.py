"""Non-trivial s=16 code-first run: anneal from many random pencil seeds,
collect raw clusters, compute structure features in Python (unbiased)."""
import vanish, json, time, math
from multiprocessing import Pool
from collections import Counter

P, S, K, T = 65537, 16, 7, 8
PETALS, STEPS, NSEED = 5, 35, 640
DOM = list(vanish.subgroup(P, S))

def run(seed):
    center, members, sizes = vanish.anneal_pencil(P, DOM, K, T, PETALS, STEPS, seed)
    agr = [[DOM[i] for i in range(S) if members[j][i] == center[i]] for j in range(len(members))]
    e1 = [sum(a) % P for a in agr]
    L = len(members)
    c = Counter(e1)
    H = -sum((n/L)*math.log2(n/L) for n in c.values()) if L else 0.0
    maxfr = (max(c.values())/L) if L else 0.0
    return dict(seed=seed, L=L, best=max(sizes) if sizes else 0, e1H=H, e1maxfr=maxfr,
                asz=sorted(set(len(a) for a in agr)), center=center, agr=agr)

if __name__ == "__main__":
    t0 = time.time()
    with Pool(8) as pool:
        recs = pool.map(run, range(NSEED))
    print(f"{NSEED} runs in {time.time()-t0:.1f}s")
    Ls = sorted(r["L"] for r in recs)
    print(f"list size: min={Ls[0]} median={Ls[len(Ls)//2]} p90={Ls[int(.9*len(Ls))]} max={Ls[-1]}")
    top = sorted(recs, key=lambda r: -r["L"])[:14]
    print("top clusters:")
    print(f"  {'L':>4} {'e1H':>6} {'maxfr':>6}  agr_sizes")
    for r in top:
        print(f"  {r['L']:>4} {r['e1H']:>6.2f} {r['e1maxfr']:>6.2f}  {r['asz']}")
    out = dict(params=dict(p=P,s=S,k=K,t=T,petals=PETALS,steps=STEPS,nseed=NSEED),
               summary=[[r["seed"],r["L"],round(r["e1H"],4),round(r["e1maxfr"],4)] for r in recs],
               top=[dict(seed=r["seed"],L=r["L"],center=r["center"],agr=r["agr"]) for r in top])
    json.dump(out, open("s16_discovery.json","w"))
    print("dumped s16_discovery.json")
