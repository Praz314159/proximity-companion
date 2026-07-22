"""s=16 at EXACT rate 1/2 (k=8, t=9, delta=0.4375), unbiased code-first sweep,
with a coverage saturation curve (distinct attractors up to shift+scale)."""
import vanish, json, time, math
from multiprocessing import Pool
from collections import Counter

P, S, K, T = 65537, 16, 8, 9        # rate = 8/16 = 1/2 ; q = t-k = 1
PETALS, STEPS, NSEED = 4, 35, 600
DOM = list(vanish.subgroup(P, S))

def run(seed):
    center, members, sizes = vanish.anneal_pencil(P, S if False else DOM, K, T, PETALS, STEPS, seed)
    agr = [[DOM[i] for i in range(S) if members[j][i] == center[i]] for j in range(len(members))]
    e1 = [sum(a) % P for a in agr]; L = len(members)
    c = Counter(e1)
    H = -sum((n/L)*math.log2(n/L) for n in c.values()) if L else 0.0
    maxfr = (max(c.values())/L) if L else 0.0
    return dict(seed=seed, L=L, e1H=H, e1maxfr=maxfr, center=center)

def canon(center):  # canonical rep under cyclic shift + scalar (RS domain symmetry)
    best = None
    for sh in range(S):
        rot = center[sh:] + center[:sh]
        fnz = next((v for v in rot if v), None)
        norm = tuple(rot) if fnz is None else tuple((v*pow(fnz,P-2,P))%P for v in rot)
        if best is None or norm < best: best = norm
    return best

if __name__ == "__main__":
    t0 = time.time()
    with Pool(8) as pool:
        recs = pool.map(run, range(NSEED))
    print(f"{NSEED} runs in {time.time()-t0:.1f}s  (s=16, k=8, rate=1/2, t=9)")
    Ls = sorted(r["L"] for r in recs)
    print(f"list size: min={Ls[0]} median={Ls[len(Ls)//2]} p90={Ls[int(.9*len(Ls))]} max={Ls[-1]}")
    print("size histogram:", dict(sorted(Counter(Ls).items())))
    # coverage: distinct attractors (canonical) vs run count
    seen, curve = set(), []
    for r in recs:
        seen.add(canon(r["center"])); curve.append(len(seen))
    print(f"distinct attractors (up to shift+scale): {len(seen)} over {NSEED} runs")
    marks = [50,100,200,400,NSEED]
    print("saturation:", {m: curve[m-1] for m in marks if m<=NSEED})
    top = sorted(recs, key=lambda r:-r["L"])[:10]
    print("top clusters (L, e1H, maxfr):", [(r["L"], round(r["e1H"],2), round(r["e1maxfr"],2)) for r in top])
    json.dump(dict(params=dict(p=P,s=S,k=K,t=T),
                   summary=[[r["seed"],r["L"],round(r["e1H"],4),round(r["e1maxfr"],4)] for r in recs],
                   saturation=curve),
              open("s16_rate_half.json","w"))
    print("dumped s16_rate_half.json")
