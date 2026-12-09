"""Two sensitivity analyses the audit asked for, both from the per-position consensus calls.

A. Multiallelic restriction. The published concordance uses every position that varies between
   individuals, which includes biallelic sites where one base is simply the reference. A site
   carrying three or more distinct consensus bases across the cohort cannot be explained by a
   single reference-vs-alternate split, so repeating the comparison there is a stricter test.

B. Clustering relative to callability. Variable positions were reported as clustered along the
   genome, but a position can only be called variable where it was callable in enough samples.
   Measuring the spatial distribution of variable sites against the distribution of CALLABLE
   sites removes the coverage explanation: if variable sites are no more clustered than callable
   sites, the clustering is a coverage artefact.

Usage: python3 G1_multi.py <cons_dir> <meta.tsv>
"""
import sys, os, glob, gzip, json
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

CONS, META = sys.argv[1], sys.argv[2]
MIN_POS = 20          # same shared-position floor as the published comparison
MIN_DEPTH = 10        # same per-position depth floor, applied to each sample separately

# Two differences from the primary consensus procedure, both deliberate and both recorded in
# the output: positions are pooled across genomes within a run pair rather than aggregated
# per genome first, and each maternal run is a separate comparison, so a child can appear
# once per maternal timepoint. `mother_run` identifies which maternal run produced each row.

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"] = ex[0], ex[1]
M = M.dropna(subset=["family", "role"])
run2fam = dict(zip(M.run_accession, M.family))
run2role = dict(zip(M.run_accession, M.role))

calls = {}
for f in sorted(glob.glob(os.path.join(CONS, "*.cons.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    if run not in run2fam:
        continue
    cb = {}
    with gzip.open(f, "rt") as fh:
        fh.readline()
        for line in fh:
            g, p, d, b, fr = line.rstrip("\n").split("\t")
            if int(d) < MIN_DEPTH:
                continue
            cb[(g, int(p))] = b
    calls[run] = cb
print("runs loaded %d (%d child, %d mother)"
      % (len(calls), sum(1 for r in calls if run2role[r] == "Child"),
         sum(1 for r in calls if run2role[r] == "Mother")), flush=True)

allele = defaultdict(set)
for run, cb in calls.items():
    for key, b in cb.items():
        allele[key].add(b)
VAR = {k for k, v in allele.items() if len(v) >= 2}
MULTI = {k for k, v in allele.items() if len(v) >= 3}
print("positions callable %d | variable (>=2 bases) %d | multiallelic (>=3) %d"
      % (len(allele), len(VAR), len(MULTI)), flush=True)

def agreement(run_a, run_b, restrict):
    ca, cb_ = calls[run_a], calls[run_b]
    shared = [k for k in ca if k in cb_ and k in restrict]
    if len(shared) < MIN_POS:
        return None, len(shared)
    same = sum(1 for k in shared if ca[k] == cb_[k])
    return same/len(shared), len(shared)

children = [r for r in calls if run2role[r] == "Child"]
mothers = [r for r in calls if run2role[r] == "Mother"]
rows = []
for restrict, label in [(VAR, "variable"), (MULTI, "multiallelic")]:
    for ch in children:
        fam = run2fam[ch]
        for mo in mothers:
            a, n = agreement(ch, mo, restrict)
            if a is None:
                continue
            rows.append(dict(restriction=label, run=ch, family=fam,
                             mother_run=mo, mother_family=run2fam[mo],
                             rel="own" if run2fam[mo] == fam else "unrelated",
                             agreement=a, n_pos=n))
A = pd.DataFrame(rows)
A.to_csv("multiallelic_agreement.csv", index=False)

out = {}
rs = np.random.RandomState(20261116)
for label, d in A.groupby("restriction"):
    fam_vals = {}
    for fam, g in d.groupby("family"):
        ow = g[g.rel == "own"].agreement
        un = g[g.rel == "unrelated"].agreement
        if len(ow) and len(un):
            fam_vals[fam] = float(ow.median() - un.median())
    if not fam_vals:
        continue
    obs = float(np.median(list(fam_vals.values())))
    fams = sorted(set(d.mother_family))
    null = []
    for _ in range(2000):
        perm = dict(zip(fams, rs.permutation(fams)))
        vals = {}
        for fam, g in d.groupby("family"):
            if fam not in perm:
                continue
            tgt = perm[fam]
            ow = g[g.mother_family == tgt].agreement
            un = g[g.mother_family != tgt].agreement
            if len(ow) and len(un):
                vals[fam] = float(ow.median() - un.median())
        if vals:
            null.append(float(np.median(list(vals.values()))))
    null = np.array(null)
    out[label] = dict(contrast=obs, n_families=len(fam_vals),
                      n_positive=int(sum(1 for v in fam_vals.values() if v > 0)),
                      null_median=float(np.median(null)),
                      null_lo=float(np.percentile(null, 2.5)),
                      null_hi=float(np.percentile(null, 97.5)),
                      p_empirical=float((1 + (null >= obs).sum())/(len(null)+1)), B=int(len(null)),
                      n_comparisons=int(len(d)),
                      median_shared_positions=float(d.n_pos.median()))
    print("  %-13s contrast %+.4f | %d/%d families positive | null %+.4f | P=%.4f | median shared pos %.0f"
          % (label, obs, out[label]["n_positive"], out[label]["n_families"],
             out[label]["null_median"], out[label]["p_empirical"],
             out[label]["median_shared_positions"]), flush=True)

by_var, by_call = defaultdict(list), defaultdict(list)
for (g, p) in allele:
    by_call[g].append(p)
for (g, p) in VAR:
    by_var[g].append(p)
clus = []
for g, vp in by_var.items():
    cp = by_call[g]
    if len(vp) < 10 or len(cp) < 50:
        continue
    vp = np.sort(np.array(vp)); cp = np.sort(np.array(cp))
    ranks = np.searchsorted(cp, vp) / len(cp)
    ks = stats.kstest(ranks, "uniform")
    clus.append(dict(genome=g, n_variable=len(vp), n_callable=len(cp),
                     ks_stat=float(ks.statistic), ks_p=float(ks.pvalue),
                     cv_var=float(np.std(np.diff(vp))/max(1e-9, np.mean(np.diff(vp)))),
                     cv_call=float(np.std(np.diff(cp))/max(1e-9, np.mean(np.diff(cp))))))
C = pd.DataFrame(clus)
C.to_csv("clustering_vs_callable.csv", index=False)
if len(C):
    sig = int((C.ks_p < 0.05).sum())
    w = stats.wilcoxon(C.cv_var, C.cv_call)
    print("\nclustering: %d genomes | %d (%.0f%%) depart from uniform spacing among callable sites at P<0.05"
          % (len(C), sig, 100*sig/len(C)), flush=True)
    print("  gap dispersion, variable vs callable: median CV %.2f vs %.2f (Wilcoxon P=%.3g)"
          % (C.cv_var.median(), C.cv_call.median(), w.pvalue), flush=True)
    out["clustering"] = dict(n_genomes=int(len(C)), n_nonuniform=sig,
                             frac_nonuniform=float(sig/len(C)),
                             cv_variable_median=float(C.cv_var.median()),
                             cv_callable_median=float(C.cv_call.median()),
                             wilcoxon_p=float(w.pvalue))
json.dump(out, open("multiallelic_clustering.json", "w"), indent=1)
print("\nwrote multiallelic_agreement.csv clustering_vs_callable.csv multiallelic_clustering.json", flush=True)
