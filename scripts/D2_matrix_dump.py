"""Dump the per-observation quantities the redesigned figures need.

Nothing new is estimated here; these are the underlying values behind numbers the paper
already reports, so that panels can show distributions instead of summary points.

  1. child_mother_matrix.csv  — Jaccard overlap for every (child sample, mother) pair,
     125 x 32, with a flag for the true mother. This is the substrate of the reunification
     result and of the own-mother excess.
  2. stratum_pairs.csv        — per (child sample, mother, stratum) sharing fraction, so the
     own-mother and unrelated baselines can be drawn separately per stratum. This is what
     shows that the rare stratum's unrelated baseline is ~zero while its effect size is small.
  3. child_carried_prevalence.csv — within-cohort prevalence of every vOTU each child carries,
     for the prevalence-position panel.

Usage: python3 D2_matrix_dump.py <profdir> <meta.tsv>
"""
import sys, glob, os
from collections import Counter
import numpy as np
import pandas as pd

PROF, META = sys.argv[1], sys.argv[2]
MIN_READS = 3_000_000
BREADTH = 0.5

det = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try:
        d = pd.read_csv(f, sep="\t")
    except Exception:
        continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    gc = [c for c in d.columns if c.lower() in ("genome", "contig", "sequence")] or [d.columns[0]]
    if cf:
        det[run] = set(d.loc[d[cf[0]] >= BREADTH, gc[0]].astype(str))
print("runs with detections: %d" % len(det), flush=True)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"], M["tp"] = ex[0], ex[1], ex[2]
M = M.dropna(subset=["family", "role"]).copy()
M["rc"] = pd.to_numeric(M.read_count, errors="coerce")
M = M[(M.rc >= MIN_READS) & (M.run_accession.isin(det))]
mom = M[M.role == "Mother"]; kid = M[M.role == "Child"]
fams = sorted(set(mom.family) & set(kid.family))
MOM = {f: set().union(*[det[r] for r in mom.loc[mom.family == f, "run_accession"]]) for f in fams}
KIDROWS = [(f, r, t) for f, r, t in
           zip(kid.family, kid.run_accession, kid.tp) if f in fams and len(det[r]) >= 5]
print("families %d | child samples %d" % (len(fams), len(KIDROWS)), flush=True)

# within-cohort prevalence, defined on mothers only (independent of the child-side quantity)
cnt = Counter(g for f in fams for g in MOM[f])
prev = {g: c / len(fams) for g, c in cnt.items()}

def stratum(g):
    p = prev.get(g, 0.0)
    return "rare" if p <= 0.10 else ("uncommon" if p <= 0.30 else "common")

# ---- 1 & 2 ----
rows, srows = [], []
for f, r, t in KIDROWS:
    ks = det[r]
    for g in fams:
        m = MOM[g]
        u = ks | m
        rows.append(dict(child_family=f, run=r, tp=t, mother_family=g,
                         is_true=int(g == f), jaccard=len(ks & m) / len(u) if u else 0.0,
                         n_shared=len(ks & m), n_child=len(ks), n_mother=len(m)))
    for s in ("rare", "uncommon", "common"):
        kss = {g for g in ks if stratum(g) == s}
        if len(kss) < 5:
            continue
        own = len(kss & MOM[f]) / len(kss)
        for g in fams:
            if g == f:
                continue
            srows.append(dict(child_family=f, run=r, stratum=s, mother_family=g,
                              rel="unrelated", frac=len(kss & MOM[g]) / len(kss),
                              n_child_stratum=len(kss)))
        srows.append(dict(child_family=f, run=r, stratum=s, mother_family=f,
                          rel="own", frac=own, n_child_stratum=len(kss)))

D = pd.DataFrame(rows); S = pd.DataFrame(srows)
D.to_csv("child_mother_matrix.csv", index=False)
S.to_csv("stratum_pairs.csv", index=False)
print("matrix rows %d (%d child x %d mothers) | stratum rows %d"
      % (len(D), D.run.nunique(), D.mother_family.nunique(), len(S)), flush=True)

# ---- 3 ----
pr = []
for f, r, t in KIDROWS:
    for g in det[r]:
        pr.append(dict(run=r, family=f, votu=g, prevalence=prev.get(g, 0.0), stratum=stratum(g)))
P = pd.DataFrame(pr)
P.to_csv("child_carried_prevalence.csv", index=False)
print("child-carried vOTU observations %d | distinct vOTUs %d" % (len(P), P.votu.nunique()), flush=True)
for s, g in P.groupby("stratum"):
    print("  %-9s %6d observations | %5d distinct vOTUs" % (s, len(g), g.votu.nunique()), flush=True)

# quick sanity: own vs unrelated medians per stratum, must reproduce stratum_excess.csv direction
print("\nper-stratum medians (sanity check against stratum_excess.csv):", flush=True)
for s, g in S.groupby("stratum"):
    o = g.loc[g.rel == "own", "frac"]; u = g.loc[g.rel == "unrelated", "frac"]
    print("  %-9s own %.4f | unrelated %.4f | diff %+.4f | frac unrelated==0 %.3f"
          % (s, o.median(), u.median(), o.median() - u.median(), (u == 0).mean()), flush=True)
print("\nwrote child_mother_matrix.csv stratum_pairs.csv child_carried_prevalence.csv", flush=True)
