# Cluster paths and scheduler accounts are parameterised: set $WORK, $PROJECT and
# $CONDA_ROOT for your site, and replace the YOUR_* scheduler fields, before running.
"""Matching accuracy restricted to each prevalence stratum (Reviewer 2, main comment 1).

The primary ranking uses all detected vOTUs, so the contribution of rare viruses to the
matching itself was never measured. This repeats the identical ranking - same 125 child
samples, same 32 candidate mothers, same Jaccard metric, same conservative tie rule
(any mother scoring at least as high as the true one counts against), same family-label
permutation null - with the vOTU set restricted to one prevalence stratum at a time.
Strata are prevalence among the 32 mothers: rare <=10%, uncommon 10-30%, common >30%,
defined before any own-versus-unrelated split, exactly as in the main analysis.
"""
import pandas as pd, numpy as np, glob, os, json, sys

W   = "$WORK/work/p8"
RUNS = sys.argv[1]
B    = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
BR   = "virus Covered Fraction"

runs = pd.read_csv(RUNS)
child_fam = dict(zip(runs.run, runs.child_family))
mi = pd.read_csv(f"{W}/mi.tsv", sep="\t")
ex = mi.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
mi["family"], mi["role"] = ex[0], ex[1]
mi = mi.dropna(subset=["family", "role"])

def detected(run):
    f = f"{W}/prof/{run}.virus.tsv.gz"
    if not os.path.exists(f): return None
    d = pd.read_csv(f, sep="\t")
    return set(d.loc[d[BR] >= 0.5, "Contig"].astype(str))

fams = sorted(set(child_fam.values()))
mother = {}
for fam in fams:
    rs = mi[(mi.family == fam) & (mi.role == "Mother")].run_accession
    s = set()
    for r in rs:
        d = detected(r)
        if d: s |= d                      # maternal timepoints pooled by union, as in the main analysis
    mother[fam] = s
mother = {k: v for k, v in mother.items() if v}
fams = sorted(mother)
print("mothers with a detected set: %d" % len(fams), flush=True)

child = {}
for r in runs.run:
    d = detected(r)
    if d: child[r] = d
print("child samples with a detected set: %d" % len(child), flush=True)

# prevalence among the 32 mothers, defined once, before any split
from collections import Counter
cnt = Counter()
for f in fams: cnt.update(mother[f])
nf = len(fams)
prev = {v: c / nf for v, c in cnt.items()}
def stratum(v):
    p = prev.get(v, 0.0)
    return "rare" if p <= 0.10 else ("uncommon" if p <= 0.30 else "common")

STR = ["rare", "uncommon", "common", "all"]
sets_by_stratum = {}
for s in STR:
    if s == "all":
        sets_by_stratum[s] = (child, mother)
    else:
        c2 = {r: {v for v in vs if stratum(v) == s} for r, vs in child.items()}
        m2 = {f: {v for v in vs if stratum(v) == s} for f, vs in mother.items()}
        sets_by_stratum[s] = (c2, m2)

def jac(a, b):
    if not a or not b: return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i)

def topk_conservative(cset, mset, assign, ks=(1, 3, 5)):
    """assign maps true family -> family treated as true (identity = observed)."""
    out = {k: 0 for k in ks}; n = 0; ranks = []
    for r, cs in cset.items():
        tf = assign.get(child_fam[r], child_fam[r])
        if tf not in mset: continue
        sc = {f: jac(cs, mset[f]) for f in mset}
        own = sc[tf]
        nge = sum(1 for f, v in sc.items() if f != tf and v >= own)   # ties count against
        ranks.append(nge + 1); n += 1
        for k in ks:
            if nge <= k - 1: out[k] += 1
    if n == 0: return None
    return {"n": n, "median_rank": float(np.median(ranks)),
            **{f"top{k}": out[k] / n for k in ks}}

rs = np.random.RandomState(20261116)
res = {}
for s in STR:
    cset, mset = sets_by_stratum[s]
    cset = {r: v for r, v in cset.items() if v}
    obs = topk_conservative(cset, mset, {})
    if obs is None:
        res[s] = {"n": 0}; print("  %-9s no evaluable samples" % s, flush=True); continue
    null = {k: [] for k in (1, 3, 5)}
    for _ in range(B):
        perm = dict(zip(fams, rs.permutation(fams)))
        v = topk_conservative(cset, mset, perm)
        if v:
            for k in (1, 3, 5): null[k].append(v[f"top{k}"])
    row = dict(obs)
    for k in (1, 3, 5):
        a = np.array(null[k])
        row[f"null_top{k}"] = float(np.median(a))
        row[f"p_top{k}"] = float((1 + (a >= obs[f"top{k}"]).sum()) / (len(a) + 1))
    row["median_child_set_size"] = float(np.median([len(v) for v in cset.values()]))
    res[s] = row
    print("  %-9s n=%3d  top1 %.3f (null %.3f, P=%.4f)  top3 %.3f  top5 %.3f  median rank %.0f  median child set %d"
          % (s, row["n"], row["top1"], row["null_top1"], row["p_top1"],
             row["top3"], row["top5"], row["median_rank"], row["median_child_set_size"]), flush=True)

json.dump({"B": B, "n_mothers": len(fams), "strata": res},
          open("stratum_matching.json", "w"), indent=1)
pd.DataFrame(res).T.to_csv("stratum_matching.csv")
print("\nwrote stratum_matching.json stratum_matching.csv", flush=True)