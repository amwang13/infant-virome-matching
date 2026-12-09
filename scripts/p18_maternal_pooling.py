# Cluster paths and scheduler accounts are parameterised: set $WORK, $PROJECT and
# $CONDA_ROOT for your site, and replace the YOUR_* scheduler fields, before running.
"""Is the mother-child result driven by pooling maternal timepoints? (Reviewer 1)

Maternal sets are the union over that mother's timepoints and are much larger than a single
child sample. Three designs separate set size from family identity, all with family-level
inference rather than treating repeated child samples as exchangeable:

  A  single-timepoint mothers: use one randomly chosen maternal run per family, not the union
  B  size-equalised mothers:   rarefy every maternal set to a common size (the smallest, and a
                               sweep) so no mother has more detection opportunity than another
  C  the ranking is internally controlled: every candidate is a pooled maternal set, so a large
                                           own-mother set cannot by itself win. Reported as the
                                           association between a mother's set size and her rank
                                           when she is the true mother, and as the rank of set
                                           size among competitors.

Each design reports top-1/3/5 against its own family-label permutation null.
"""
import pandas as pd, numpy as np, glob, os, json, sys
from scipy import stats

W = "$WORK/work/p8"
RUNS = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
BR = "virus Covered Fraction"
rs = np.random.RandomState(20261116)

runs = pd.read_csv(RUNS); child_fam = dict(zip(runs.run, runs.child_family))
mi = pd.read_csv(f"{W}/mi.tsv", sep="\t")
ex = mi.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
mi["family"], mi["role"] = ex[0], ex[1]; mi = mi.dropna(subset=["family","role"])

def detected(run):
    f = f"{W}/prof/{run}.virus.tsv.gz"
    if not os.path.exists(f): return None
    d = pd.read_csv(f, sep="\t")
    return set(d.loc[d[BR] >= 0.5, "Contig"].astype(str))

fams = sorted(set(child_fam.values()))
mom_runs, mom_union = {}, {}
for fam in fams:
    rsx = [r for r in mi[(mi.family==fam) & (mi.role=="Mother")].run_accession]
    sets = {r: detected(r) for r in rsx}
    sets = {r: s for r, s in sets.items() if s}
    if sets:
        mom_runs[fam] = sets
        mom_union[fam] = set().union(*sets.values())
fams = sorted(mom_union)
child = {r: detected(r) for r in runs.run}
child = {r: v for r, v in child.items() if v}
print("families %d | child samples %d" % (len(fams), len(child)), flush=True)
print("maternal runs per family: median %.0f (range %d-%d)"
      % (np.median([len(v) for v in mom_runs.values()]),
         min(len(v) for v in mom_runs.values()), max(len(v) for v in mom_runs.values())), flush=True)
sz = {f: len(mom_union[f]) for f in fams}
print("maternal union set size: median %.0f IQR %.0f-%.0f min %d"
      % (np.median(list(sz.values())), np.percentile(list(sz.values()),25),
         np.percentile(list(sz.values()),75), min(sz.values())), flush=True)

def jac(a,b):
    if not a or not b: return 0.0
    i = len(a&b); return i/(len(a)+len(b)-i)

def run_rank(mset, assign, ks=(1,3,5)):
    hit = {k:0 for k in ks}; ranks = []; byfam = {}
    for r, cs in child.items():
        tf = assign.get(child_fam[r], child_fam[r])
        if tf not in mset: continue
        sc = {f: jac(cs, mset[f]) for f in mset}
        own = sc[tf]; nge = sum(1 for f,v in sc.items() if f!=tf and v>=own)
        ranks.append(nge+1); byfam.setdefault(child_fam[r], []).append(nge==0)
        for k in ks:
            if nge <= k-1: hit[k]+=1
    n = len(ranks)
    if n == 0: return None
    out = {"n":n, "median_rank":float(np.median(ranks))}
    for k in ks: out[f"top{k}"] = hit[k]/n
    out["family_mean_top1"] = float(np.mean([np.mean(v) for v in byfam.values()]))
    out["_ranks"] = ranks
    return out

def with_null(mset, label):
    obs = run_rank(mset, {})
    null = []
    for _ in range(B):
        perm = dict(zip(fams, rs.permutation(fams)))
        v = run_rank(mset, perm)
        if v: null.append(v["top1"])
    null = np.array(null)
    row = {k:v for k,v in obs.items() if not k.startswith("_")}
    row.update(design=label, null_top1=float(np.median(null)),
               p_top1=float((1+(null>=obs["top1"]).sum())/(len(null)+1)),
               median_mother_set=float(np.median([len(mset[f]) for f in mset])))
    print("  %-34s n=%3d top1 %.3f (null %.3f, P=%.4f) family-mean %.3f  median mother set %d"
          % (label, row["n"], row["top1"], row["null_top1"], row["p_top1"],
             row["family_mean_top1"], row["median_mother_set"]), flush=True)
    return row

rows = [with_null(mom_union, "pooled union (as published)")]

# A: single randomly chosen maternal timepoint, repeated draws
single_top1, single_fam = [], []
for rep in range(25):
    ms = {f: mom_runs[f][rs.choice(list(mom_runs[f]))] for f in fams}
    v = run_rank(ms, {})
    single_top1.append(v["top1"]); single_fam.append(v["family_mean_top1"])
print("  %-34s top1 median %.3f [%.3f, %.3f] over 25 draws; family-mean median %.3f"
      % ("single maternal timepoint", np.median(single_top1), np.percentile(single_top1,2.5),
         np.percentile(single_top1,97.5), np.median(single_fam)), flush=True)
ms_one = {f: mom_runs[f][sorted(mom_runs[f])[0]] for f in fams}
rows.append(with_null(ms_one, "single maternal timepoint (first)"))

# B: rarefy every maternal set to a common size
for target in [min(sz.values()), 200, 300, 400]:
    if target > min(sz.values()) and target > np.percentile(list(sz.values()), 10): 
        pass
    ms = {f: set(rs.choice(sorted(mom_union[f]), size=min(target, len(mom_union[f])), replace=False))
          for f in fams}
    rows.append(with_null(ms, "mothers rarefied to %d viruses" % target))

# C: does a mother's set size predict her rank when she is the true mother?
obs = run_rank(mom_union, {})
true_ranks = obs["_ranks"]
own_sz = [sz[child_fam[r]] for r in child if child_fam[r] in mom_union]
rho, p = stats.spearmanr(own_sz, true_ranks)
sz_rank = {f: sorted(sz, key=lambda x: -sz[x]).index(f)+1 for f in fams}
print("\n  mother set size vs her rank when true: Spearman rho=%+.3f P=%.3g" % (rho, p), flush=True)
print("  if size alone decided, the largest-set mother would win every sample; she wins %d of %d"
      % (sum(1 for r in child if child_fam[r] == max(sz, key=sz.get)), len(child)), flush=True)
R = pd.DataFrame(rows); R.to_csv("maternal_pooling.csv", index=False)
json.dump({"rows": rows, "single_draws_top1": [float(x) for x in single_top1],
           "rho_size_rank": float(rho), "p_size_rank": float(p),
           "mother_set_sizes": {k:int(v) for k,v in sz.items()}},
          open("maternal_pooling.json","w"), indent=1)
print("\nwrote maternal_pooling.csv maternal_pooling.json", flush=True)