"""Recheck the infant result under symmetric filtering.

Bug found in p6/52: the adult arm required loo[x] > 0, which drops vOTUs carried by
that adult alone; the infant arm had no such requirement. Adults therefore lost their
rarest strains while infants kept theirs, which by itself pushes AUC below 0.5 —
the direction of the reported result.

Three variants, all applying identical inclusion rules to both arms:
  V1  both arms keep every vOTU present in the adult reference
  V2  both arms drop vOTUs carried by exactly one adult (mirrors the adult
      singleton exclusion on the infant side)
  V3  restrict both arms to vOTUs seen in >=2 adults
"""
import sys, numpy as np, pandas as pd
from math import erfc, sqrt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
A = pd.read_pickle(f"{OUT}/_A.pkl")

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

def run(variant):
    rows = []
    for st, sub in A.groupby("study_id"):
        inf = sub[sub.grp == "infant"]; adu = sub[sub.grp == "adult"]
        if inf.sample_name.nunique() < 5 or adu.sample_name.nunique() < 20: continue
        n_adu = adu.sample_name.nunique()
        cnt = adu.groupby("genome").sample_name.nunique()
        keep_pool = set(cnt[cnt >= 2].index) if variant == "V3" else set(cnt.index)

        for s, d in inf.groupby("sample_name"):
            own = set(d.genome.unique())
            g = [x for x in own if x in keep_pool]
            if variant == "V2":
                g = [x for x in g if cnt[x] >= 2]
            if len(g) < 5: continue
            pr = cnt[g]/n_adu
            rows.append(dict(study=st, sample=s, grp="infant",
                             n_total=len(own), n_used=len(g), med_prev=float(pr.median())))

        for s, d in adu.groupby("sample_name"):
            own = set(d.genome.unique())
            loo = cnt.copy()
            loo[loo.index.isin(own)] -= 1
            g = [x for x in own if x in keep_pool]
            if variant == "V2":
                g = [x for x in g if cnt[x] >= 2]
            if len(g) < 5: continue
            pr = loo[g]/(n_adu - 1)
            rows.append(dict(study=st, sample=s, grp="adult",
                             n_total=len(own), n_used=len(g), med_prev=float(pr.median())))
    P = pd.DataFrame(rows)
    print("\n=== %s ===" % variant, flush=True)
    for st, sub in P.groupby("study"):
        i = sub[sub.grp == "infant"]; a = sub[sub.grp == "adult"]
        if len(i) < 5 or len(a) < 10: continue
        auc, p = mwu(i.med_prev.values, a.med_prev.values)
        print("  study %-5s infant %.4f (n=%d) | adult %.4f (n=%d) | AUC %.3f p=%.2g"
              % (st, i.med_prev.median(), len(i), a.med_prev.median(), len(a), auc, p), flush=True)
        print("            vOTUs used: infant %.0f | adult %.0f"
              % (i.n_used.median(), a.n_used.median()), flush=True)
    return P

for v in ["V1", "V2", "V3"]:
    run(v)

print("\n=== ORIGINAL (asymmetric, for comparison) ===", flush=True)
rows = []
for st, sub in A.groupby("study_id"):
    inf = sub[sub.grp == "infant"]; adu = sub[sub.grp == "adult"]
    if inf.sample_name.nunique() < 5 or adu.sample_name.nunique() < 20: continue
    n_adu = adu.sample_name.nunique()
    prev = adu.groupby("genome").sample_name.nunique()/n_adu
    cnt = adu.groupby("genome").sample_name.nunique()
    for s, d in inf.groupby("sample_name"):
        g = [x for x in d.genome.unique() if x in prev.index]
        if len(g) < 5: continue
        rows.append(dict(study=st, grp="infant", med_prev=float(prev[g].median())))
    for s, d in adu.groupby("sample_name"):
        own = set(d.genome.unique()); loo = cnt.copy()
        loo[loo.index.isin(own)] -= 1; loo = loo/(n_adu-1)
        g = [x for x in own if x in loo.index and loo[x] > 0]
        if len(g) < 5: continue
        rows.append(dict(study=st, grp="adult", med_prev=float(loo[g].median())))
P = pd.DataFrame(rows)
for st, sub in P.groupby("study"):
    i = sub[sub.grp == "infant"]; a = sub[sub.grp == "adult"]
    if len(i) < 5 or len(a) < 10: continue
    auc, p = mwu(i.med_prev.values, a.med_prev.values)
    print("  study %-5s AUC %.3f p=%.2g" % (st, auc, p), flush=True)
