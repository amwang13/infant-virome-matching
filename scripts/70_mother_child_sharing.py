"""Mother-infant cohort: are the rare strains infants carry inherited from their own mother?

Design (each control precedes the claim it protects):
  H1  Fraction of a child's vOTUs shared with its OWN mother exceeds the fraction
      shared with UNRELATED mothers. The unrelated pairs are the control for
      "rare strains are rare, so sharing is low by construction".
  H2  If H1 holds, does the fraction change across the first three months?
  H3  Are the maternally shared strains rare at the population scale? That is what
      would connect this cohort to the UHGV observation.

Input: per-run CoverM coverage tables (.virus.tsv.gz) from the profiling array.
"""
import sys, os, glob
import numpy as np, pandas as pd
from math import erfc, sqrt

PROF = sys.argv[1]
META = sys.argv[2]
OUT  = sys.argv[3] if len(sys.argv) > 3 else "."
BREADTH = 0.50          # symmetric threshold, same as the main analysis

def mwu(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3: return np.nan, np.nan
    allv = np.concatenate([a, b]); rk = pd.Series(allv).rank().values
    U = rk[:n1].sum() - n1*(n1+1)/2
    _, c = np.unique(allv, return_counts=True); tie = ((c**3 - c).sum())
    den = (n1+n2)*(n1+n2-1)
    sd = np.sqrt(n1*n2/12*((n1+n2+1) - tie/den)) if den > 0 else 0
    z = (U - n1*n2/2)/sd if sd > 0 else 0.0
    return U/(n1*n2), erfc(abs(z)/sqrt(2))

MIN_READS = 3_000_000   # 29/286 runs fall below 1M reads, and 29 of the 42 Birth
                        # (meconium) runs are among them — low biomass, not a technical
                        # fault. A shallow run yields false absences, and absence is
                        # exactly what this analysis reads, so they are excluded.

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"], M["tp"] = ex[0], ex[1], ex[2]
M = M.dropna(subset=["family", "role"])
M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
n_before = len(M)
M = M[M.read_count >= MIN_READS]
print("depth filter (>=%.0fM reads): %d -> %d runs" % (MIN_READS/1e6, n_before, len(M)), flush=True)
print("  by timepoint: %s" % dict(M[M.role == "Child"].tp.value_counts()), flush=True)
print("metadata: %d runs | %d families | mothers %d children %d" %
      (len(M), M.family.nunique(), (M.role == "Mother").sum(), (M.role == "Child").sum()), flush=True)

det = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try:
        d = pd.read_csv(f, sep="\t")
    except Exception as e:
        print("  skip %s: %s" % (run, e), flush=True); continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    if not cf: continue
    gid = d.columns[0]
    det[run] = set(d.loc[d[cf[0]] >= BREADTH, gid].astype(str))
print("runs with coverage data: %d" % len(det), flush=True)
if len(det) < 20:
    print("too few runs profiled so far; rerun once the array finishes"); sys.exit(0)

M = M[M.run_accession.isin(det)]
print("analysable: %d runs | %d families" % (len(M), M.family.nunique()), flush=True)

mom_runs = M[M.role == "Mother"].groupby("family").run_accession.apply(list).to_dict()
MOM = {f: set().union(*[det[r] for r in rs]) for f, rs in mom_runs.items() if rs}
kid = M[M.role == "Child"]
print("families with maternal data: %d" % len(MOM), flush=True)

# population prevalence computed from mothers only, so children never define it
allm = list(MOM.values())
cnt = {}
for s in allm:
    for g in s: cnt[g] = cnt.get(g, 0) + 1
prev = {g: c/len(allm) for g, c in cnt.items()}

rows = []
for _, r in kid.iterrows():
    fam, run, tp = r.family, r.run_accession, r.tp
    kset = det[run]
    if len(kset) < 5: continue
    if fam not in MOM: continue
    for other_f, oset in MOM.items():
        if len(oset) < 5: continue
        rel = "own" if other_f == fam else "unrelated"
        shared = kset & oset
        rows.append(dict(family=fam, run=run, tp=tp, rel=rel, other=other_f,
                         n_kid=len(kset), n_mom=len(oset), n_shared=len(shared),
                         jaccard=len(shared)/len(kset | oset),
                         frac_of_kid=len(shared)/len(kset),
                         med_prev_shared=float(np.median([prev[g] for g in shared])) if shared else np.nan))
P = pd.DataFrame(rows)
print("pair records: %d (own %d, unrelated %d)" %
      (len(P), (P.rel == "own").sum(), (P.rel == "unrelated").sum()), flush=True)

print("\n" + "=" * 64)
print("H1  child vs own mother, against unrelated mothers")
print("=" * 64, flush=True)
o = P[P.rel == "own"]; u = P[P.rel == "unrelated"]
for col, lab in [("frac_of_kid", "fraction of child's vOTUs"), ("jaccard", "Jaccard")]:
    auc, p = mwu(o[col].dropna().values, u[col].dropna().values)
    print("  %-26s own %.4f | unrelated %.4f | AUC %.3f  p=%.2g"
          % (lab, o[col].median(), u[col].median(), auc, p), flush=True)

print("\n" + "=" * 64)
print("H2  across the first three months")
print("=" * 64, flush=True)
for tp in ["Birth", "14 days", "1 month", "2 months", "3 months"]:
    a = o[o.tp == tp]; b = u[u.tp == tp]
    if len(a) < 3: continue
    auc, p = mwu(a.frac_of_kid.values, b.frac_of_kid.values)
    print("  %-10s n=%3d  own %.4f | unrelated %.4f | AUC %.3f p=%.2g"
          % (tp, len(a), a.frac_of_kid.median(), b.frac_of_kid.median(), auc, p), flush=True)

print("\n" + "=" * 64)
print("H3  are maternally shared strains rare in the population")
print("=" * 64, flush=True)
a = o.med_prev_shared.dropna(); b = u.med_prev_shared.dropna()
if len(a) >= 5 and len(b) >= 5:
    auc, p = mwu(a.values, b.values)
    print("  prevalence of shared strains: own %.4f | unrelated %.4f | AUC %.3f p=%.2g"
          % (a.median(), b.median(), auc, p), flush=True)

P.to_csv(os.path.join(OUT, "mother_child_pairs.csv"), index=False)
print("\nSAVED", flush=True)
