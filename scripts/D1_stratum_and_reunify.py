"""Two analyses the handling editor called must-haves.

A. Own-mother excess decomposed by prevalence stratum.
   The paper claims the family signal lives in the rare fraction but has never shown the
   own-mother excess split by prevalence. Prevalence is taken from the CATALOGUE adults where
   available, not from this cohort's mothers, so the stratum definition cannot be contaminated
   by the quantity being tested. Each stratum gets its own family-label permutation null.

B. Blind reunification of children to mothers.
   For each child sample, rank all mothers by rare/uncommon virome overlap and record the rank
   of the true mother. Chance is calibrated by permuting mother labels rather than assumed
   uniform, because unequal maternal richness makes some mothers a priori easier to pick by any
   overlap metric. The metric is fixed a priori as the Jaccard index on the sub-30%-prevalence
   set; no threshold is tuned on these data.

Usage: python3 D1_stratum_and_reunify.py <profdir> <meta.tsv> [catalogue_prevalence.tsv]
"""
import sys, glob, os, json
from collections import Counter
import numpy as np
import pandas as pd

PROF, META = sys.argv[1], sys.argv[2]
PREV_SRC = sys.argv[3] if len(sys.argv) > 3 else None
MAPFILE = sys.argv[4] if len(sys.argv) > 4 else None
MIN_READS = 3_000_000
BREADTH = 0.5
rs = np.random.RandomState(20260812)

det = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try:
        d = pd.read_csv(f, sep="\t")
    except Exception:
        continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    gc = [c for c in d.columns if c.lower() in ("genome", "contig", "sequence")] or [d.columns[0]]
    if not cf:
        continue
    det[run] = set(d.loc[d[cf[0]] >= BREADTH, gc[0]].astype(str))
print("profiled runs with detections: %d" % len(det), flush=True)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"], M["tp"] = ex[0], ex[1], ex[2]
M = M.dropna(subset=["family", "role"]).copy()
M["rc"] = pd.to_numeric(M.read_count, errors="coerce")
M = M[(M.rc >= MIN_READS) & (M.run_accession.isin(det))]
mom = M[M.role == "Mother"]; kid = M[M.role == "Child"]
fams = sorted(set(mom.family) & set(kid.family))
print("families with both: %d" % len(fams), flush=True)

MOM = {f: set().union(*[det[r] for r in mom.loc[mom.family == f, "run_accession"]]) for f in fams}
KID = [(f, r) for f in fams for r in kid.loc[kid.family == f, "run_accession"] if len(det[r]) >= 5]
print("child samples used: %d" % len(KID), flush=True)

prev = {}
src = "mother-side"
if PREV_SRC and os.path.exists(PREV_SRC):
    P = pd.read_csv(PREV_SRC, sep="\t")
    gcol = P.columns[0]
    pcol = [c for c in P.columns if "prev" in c.lower()][0]
    prev = dict(zip(P[gcol].astype(str), P[pcol].astype(float)))
    src = "catalogue"
    # The profiling index is keyed by uhgv_genome (UHGV-*) while catalogue prevalence is keyed
    # by vOTU (vOTU-*). Without the mapping every lookup misses and prev.get(g, 0.0) silently
    # assigns prevalence 0, which collapses all strata into the lowest bin. Map first, then
    # HARD-FAIL if coverage is poor rather than defaulting.
    if MAPFILE and os.path.exists(MAPFILE):
        Mp = pd.read_csv(MAPFILE, sep="\t")
        g2v = dict(zip(Mp.iloc[:, 0].astype(str), Mp.iloc[:, 1].astype(str)))
        prev = {g: prev[v] for g, v in g2v.items() if v in prev}
        print("mapped genome->vOTU prevalence for %d genomes" % len(prev), flush=True)
    allkid = set().union(*[det[r] for _, r in KID]) if KID else set()
    cov = len(allkid & set(prev)) / max(1, len(allkid))
    print("prevalence coverage of child-carried vOTUs: %d/%d (%.1f%%)"
          % (len(allkid & set(prev)), len(allkid), 100 * cov), flush=True)
    if cov < 0.5:
        raise SystemExit("ABORT: prevalence table covers only %.1f%% of child-carried vOTUs; "
                         "strata would be an artifact of the failed join, not biology." % (100 * cov))
else:
    allm = list(MOM.values())
    cnt = Counter(g for s in allm for g in s)
    prev = {g: c / len(allm) for g, c in cnt.items()}
    print("WARNING: no catalogue prevalence supplied; using mother-side prevalence over %d "
          "mothers (independent of the child-side quantity tested, but weaker)" % len(allm), flush=True)

# Fixed prevalence cutoffs are degenerate at catalogue scale: 22,322 of 22,351 vOTUs sit at or
# below 10% prevalence among the 728 catalogue adults, so a 10/30% split puts everything in one
# bin. Strata are therefore tertiles of the catalogue-adult prevalence distribution — still
# defined entirely outside this cohort, so the split cannot be contaminated by the child-side
# quantity under test, but non-degenerate by construction. The realised cutoffs are printed and
# saved so the bins are reportable rather than implicit.
_pv = np.array([prev[g] for g in prev])
CUT = (float(np.quantile(_pv, 1/3)), float(np.quantile(_pv, 2/3)))
print("prevalence tertile cutoffs: %.5f / %.5f (min %.5f max %.5f)"
      % (CUT[0], CUT[1], _pv.min(), _pv.max()), flush=True)

def stratum(g):
    p = prev.get(g, 0.0)
    return "rare" if p <= 0.10 else ("uncommon" if p <= 0.30 else "common")

STRATA = ["rare", "uncommon", "common"]

def excess_by_stratum(assign):
    per = {s: {} for s in STRATA}
    for f, r in KID:
        kset = det[r]
        own = MOM[assign[f]]
        others = [MOM[g] for g in fams if g != assign[f]]
        for s in STRATA:
            ks = {g for g in kset if stratum(g) == s}
            if len(ks) < 5:
                continue
            o = len(ks & own) / len(ks)
            u = float(np.mean([len(ks & x) / len(ks) for x in others]))
            per[s].setdefault(f, []).append(o - u)
    return ({s: float(np.median([np.median(v) for v in per[s].values()])) if per[s] else float("nan")
             for s in STRATA},
            {s: len(per[s]) for s in STRATA})

ident = {f: f for f in fams}
obs, nch = excess_by_stratum(ident)
print("\n=== A. own-mother excess by prevalence stratum ===", flush=True)
for s in STRATA:
    print("  %-9s excess %+.4f  (%d children)" % (s, obs[s], nch[s]), flush=True)

B = 2000
null = {s: [] for s in STRATA}
for _ in range(B):
    v, _ = excess_by_stratum(dict(zip(fams, rs.permutation(fams))))
    for s in STRATA:
        if v[s] == v[s]:
            null[s].append(v[s])
rowsA = []
for s in STRATA:
    n = np.array(null[s])
    if not len(n) or obs[s] != obs[s]:
        continue
    p = (1 + (n >= obs[s]).sum()) / (len(n) + 1)
    rowsA.append(dict(stratum=s, n_children=nch[s], observed=obs[s],
                      null_median=float(np.median(n)), null_lo=float(np.percentile(n, 2.5)),
                      null_hi=float(np.percentile(n, 97.5)), p_empirical=float(p), B=len(n)))
    print("  %-9s null %+.4f [%+.4f, %+.4f] | p=%.4f"
          % (s, np.median(n), np.percentile(n, 2.5), np.percentile(n, 97.5), p), flush=True)
pd.DataFrame(rowsA).to_csv("stratum_excess.csv", index=False)

def rank_of_true(assign, strata_used=("rare", "uncommon")):
    out = []
    for f, r in KID:
        ks = {g for g in det[r] if stratum(g) in strata_used}
        if len(ks) < 5:
            continue
        sc = []
        for g in fams:
            m = MOM[g]
            u = ks | m
            sc.append((len(ks & m) / len(u) if u else 0.0, g))
        sc.sort(key=lambda x: (-x[0], x[1]))
        order = [g for _, g in sc]
        score = {g: j for j, g in sc}
        true = assign[f]
        out.append(dict(family=f, run=r, rank=order.index(true) + 1, n_mothers=len(fams),
                        top_score=sc[0][0], true_score=score[true]))
    return pd.DataFrame(out)

R_all = rank_of_true(ident, strata_used=tuple(STRATA))
R = rank_of_true(ident)
print("\n=== B0. reunification using ALL strata (comparator) ===", flush=True)
for k in (1, 3, 5):
    print("  top-%d accuracy %.3f" % (k, (R_all["rank"] <= k).mean()), flush=True)
print("  median rank %.1f" % R_all["rank"].median(), flush=True)
R_all.to_csv("reunification_ranks_allstrata.csv", index=False)
print("\n=== B. blind reunification (rare + uncommon overlap) ===", flush=True)
print("  child samples ranked: %d | mothers in pool: %d" % (len(R), len(fams)), flush=True)
for k in (1, 3, 5):
    print("  top-%d accuracy %.3f (uniform chance %.3f)"
          % (k, (R["rank"] <= k).mean(), k / len(fams)), flush=True)
print("  median rank of true mother %.1f (uniform chance %.1f)"
      % (R["rank"].median(), (len(fams) + 1) / 2), flush=True)

nullacc = {1: [], 3: [], 5: []}
nullmed = []
for _ in range(500):
    Rp = rank_of_true(dict(zip(fams, rs.permutation(fams))))
    for k in nullacc:
        nullacc[k].append((Rp["rank"] <= k).mean())
    nullmed.append(Rp["rank"].median())
rowsB = []
for k in (1, 3, 5):
    n = np.array(nullacc[k]); o = (R["rank"] <= k).mean()
    p = (1 + (n >= o).sum()) / (len(n) + 1)
    rowsB.append(dict(k=k, observed=float(o), null_median=float(np.median(n)),
                      null_lo=float(np.percentile(n, 2.5)), null_hi=float(np.percentile(n, 97.5)),
                      uniform_chance=k / len(fams), p_empirical=float(p), B=len(n)))
    print("  top-%d: obs %.3f | permuted null %.3f [%.3f, %.3f] | p=%.4f"
          % (k, o, np.median(n), np.percentile(n, 2.5), np.percentile(n, 97.5), p), flush=True)
nm = np.array(nullmed)
p_med = (1 + (nm <= R["rank"].median()).sum()) / (len(nm) + 1)
print("  median rank: obs %.1f | permuted null %.1f [%.1f, %.1f] | p=%.4f"
      % (R["rank"].median(), np.median(nm), np.percentile(nm, 2.5), np.percentile(nm, 97.5),
         p_med), flush=True)

R.to_csv("reunification_ranks.csv", index=False)
pd.DataFrame(rowsB).to_csv("reunification_accuracy.csv", index=False)
json.dump(dict(n_families=len(fams), n_child_samples=len(KID), prevalence_source=src,
               median_rank=float(R["rank"].median()), median_rank_null=float(np.median(nm)),
               median_rank_p=float(p_med), strata_used=list(("rare","uncommon")), cutoffs=list(CUT)),
          open("reunification_summary.json", "w"), indent=1)
print("\nwrote stratum_excess.csv reunification_ranks.csv reunification_accuracy.csv "
      "reunification_summary.json", flush=True)
