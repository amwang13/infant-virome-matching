# Cluster paths and scheduler accounts are parameterised: set $WORK, $PROJECT and
# $CONDA_ROOT for your site, and replace the YOUR_* scheduler fields, before running.
"""Does excluding rRNA-bearing reference sequences change the result? (Reviewer 1)

barrnap over all 168,536 vOTU representatives flags 323 with an rRNA-like feature.
This measures how often those 323 are detected in this cohort and repeats the closed-set
ranking with them removed from every child and maternal set.
"""
import pandas as pd, numpy as np, glob, os, json, sys
W = "$WORK/work/p8"
RR = "$WORK/work/rrna/rrna_contigs.txt"
BR = "virus Covered Fraction"
rs = np.random.RandomState(20261116)

# Two input modes. The cluster mode reads the raw per-run profiling output, which is too
# large to deposit. The --from-csv mode reconstructs the same detected sets from the
# deposited detection table and manifest, so this analysis is reproducible from the
# package alone; the flagged list is deposited either way.
FROM_CSV = len(sys.argv) > 1 and sys.argv[1] == "--from-csv"
if FROM_CSV:
    PKG = sys.argv[2]
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    bad = set(open(os.path.join(PKG, "data", "rrna_flagged_votus.txt")).read().split())
    print("rRNA-flagged reference sequences: %d" % len(bad), flush=True)
    D = pd.read_csv(os.path.join(PKG, "data", "sample_by_votu_detections.csv.gz"))
    MM = pd.read_csv(os.path.join(PKG, "data", "manifest_mother_child_matching.csv"))
    det = {r: set(g.votu.astype(str)) for r, g in D.groupby("run_accession")}
    Md = MM[MM.depth_pass]
    fams = sorted(set(Md[Md.role == "Mother"].family) & set(Md[Md.role == "Child"].family))
    mother = {f: set().union(*[det.get(r, set())
                               for r in Md[(Md.role == "Mother") & (Md.family == f)].run_accession])
              for f in fams}
    mother = {f: v for f, v in mother.items() if v}
    fams = sorted(mother)
    kid = Md[(Md.role == "Child") & Md.family.isin(fams)]
    child = {r.run_accession: det[r.run_accession] for _, r in kid.iterrows()
             if len(det.get(r.run_accession, set())) >= 5}
    child_fam = dict(zip(kid.run_accession, kid.family))
else:
    RUNS = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    bad = set(open(RR).read().split())
    print("rRNA-flagged reference sequences: %d" % len(bad), flush=True)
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
    mother = {}
    for fam in fams:
        s = set()
        for r in mi[(mi.family==fam)&(mi.role=="Mother")].run_accession:
            v = detected(r)
            if v: s |= v
        if s: mother[fam] = s
    fams = sorted(mother)
    child = {r: detected(r) for r in runs.run}; child = {r:v for r,v in child.items() if v}

allv = set().union(*child.values()) | set().union(*mother.values())
hit = allv & bad
print("distinct vOTUs detected in this cohort: %d" % len(allv), flush=True)
print("of those, rRNA-flagged: %d (%.2f%% of detected)" % (len(hit), 100*len(hit)/len(allv)), flush=True)
nchild = sum(1 for v in child.values() if v & bad)
print("child samples containing at least one flagged vOTU: %d of %d" % (nchild, len(child)), flush=True)
frac = [len(v & bad)/len(v) for v in child.values()]
print("share of a child's detected set that is flagged: median %.4f max %.4f"
      % (np.median(frac), max(frac)), flush=True)

def jac(a,b):
    if not a or not b: return 0.0
    i = len(a&b); return i/(len(a)+len(b)-i)
def rank_all(cset, mset, assign, ks=(1,3,5)):
    hits = {k:0 for k in ks}; ranks=[]; byfam={}
    for r, cs in cset.items():
        tf = assign.get(child_fam[r], child_fam[r])
        if tf not in mset: continue
        sc = {f: jac(cs, mset[f]) for f in mset}
        own = sc[tf]; nge = sum(1 for f,v in sc.items() if f!=tf and v>=own)
        ranks.append(nge+1); byfam.setdefault(child_fam[r], []).append(nge==0)
        for k in ks:
            if nge<=k-1: hits[k]+=1
    n=len(ranks)
    if n==0: return None
    o={"n":n,"median_rank":float(np.median(ranks)),
       "family_mean_top1":float(np.mean([np.mean(v) for v in byfam.values()]))}
    for k in ks: o[f"top{k}"]=hits[k]/n
    return o
def with_null(cset, mset, label):
    obs = rank_all(cset, mset, {})
    null=[]
    for _ in range(B):
        perm = dict(zip(fams, rs.permutation(fams)))
        v = rank_all(cset, mset, perm)
        if v: null.append(v["top1"])
    null=np.array(null)
    row=dict(obs); row.update(design=label, null_top1=float(np.median(null)),
             p_top1=float((1+(null>=obs["top1"]).sum())/(len(null)+1)))
    print("  %-30s n=%3d top1 %.4f (null %.3f, P=%.4f) top3 %.3f top5 %.3f family-mean %.4f"
          % (label,row["n"],row["top1"],row["null_top1"],row["p_top1"],row["top3"],row["top5"],
             row["family_mean_top1"]), flush=True)
    return row
rows = [with_null(child, mother, "all reference sequences"),
        with_null({r:(v-bad) for r,v in child.items() if v-bad},
                  {f:(v-bad) for f,v in mother.items()}, "rRNA-flagged removed")]
json.dump({"n_flagged": len(bad), "n_detected": len(allv), "n_flagged_detected": len(hit),
           "n_child_with_flagged": int(nchild), "median_share": float(np.median(frac)),
           "max_share": float(max(frac)), "rows": rows}, open("rrna_exclusion.json","w"), indent=1)
pd.DataFrame(rows).to_csv("rrna_exclusion.csv", index=False)
print("\nwrote rrna_exclusion.json rrna_exclusion.csv", flush=True)