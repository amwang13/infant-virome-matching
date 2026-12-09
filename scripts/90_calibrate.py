"""Audit the refutation itself.

I killed the infant claim by rerunning with symmetric inclusion rules. But a repair
can be wrong too. The decisive test is calibration: feed data with NO age effect
into each pipeline variant and see what it returns. A variant that returns 0.5 on
null data is unbiased; a variant that returns something else is broken, whichever
direction it points.

Construction of the null: take ONLY adults from each study, randomly relabel a
subset (matched to the real infant count) as "pseudo-infants", and run each variant.
There is no age difference by construction, so the correct answer is AUC 0.5.

Then: if V1 calibrates at 0.5, its real-data answer (study2 0.746, study21 0.379)
is a genuine disagreement between studies and the claim is dead. If V1 is itself
biased, the disagreement may be an artefact of the repair rather than of biology.
"""
import sys, numpy as np, pandas as pd
from math import erfc, sqrt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
A = pd.read_pickle(f"{OUT}/_A.pkl")
rs = np.random.RandomState(20260811)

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

def statistic(focal_samples, ref_samples, sub, variant):
    """median prevalence, among ref_samples, of the vOTUs each focal sample carries.

    focal samples are scored against the full reference panel; reference samples are
    scored leave-one-out. Exactly the structure of the original analysis.
    """
    n_ref = len(ref_samples)
    g_by_s = sub.groupby("sample_name").genome.apply(set)
    cnt = pd.Series(0, index=sorted(set().union(*[g_by_s[s] for s in ref_samples])), dtype=float)
    for s in ref_samples:
        for g in g_by_s[s]:
            if g in cnt.index: cnt[g] += 1
    pool = set(cnt[cnt >= 2].index) if variant == "V3" else set(cnt.index)

    def score(s, loo):
        own = g_by_s[s]
        if variant == "ORIGINAL":
            if loo:
                l = cnt.copy()
                for g in own:
                    if g in l.index: l[g] -= 1
                l = l/(n_ref-1)
                g_ = [x for x in own if x in l.index and l[x] > 0]   # the asymmetry
                return float(np.median(l[g_])) if len(g_) >= 5 else np.nan
            g_ = [x for x in own if x in cnt.index]
            return float(np.median((cnt/n_ref)[g_])) if len(g_) >= 5 else np.nan
        # symmetric variants
        g_ = [x for x in own if x in pool]
        if variant == "V2": g_ = [x for x in g_ if cnt[x] >= 2]
        if len(g_) < 5: return np.nan
        if loo:
            l = cnt.copy()
            for g in own:
                if g in l.index: l[g] -= 1
            return float(np.median((l/(n_ref-1))[g_]))
        return float(np.median((cnt/n_ref)[g_]))

    f = [score(s, loo=False) for s in focal_samples]
    r = [score(s, loo=True) for s in ref_samples]
    return np.array([x for x in f if x == x]), np.array([x for x in r if x == x])

print("=== calibration: pseudo-infants drawn from adults only (true AUC = 0.5) ===", flush=True)
for st, sub in A.groupby("study_id"):
    inf = sub[sub.grp == "infant"]; adu = sub[sub.grp == "adult"]
    n_inf = inf.sample_name.nunique()
    adults = sorted(adu.sample_name.unique())
    if n_inf < 5 or len(adults) < 40: continue
    print("\nstudy %-5s (%d adults, drawing %d pseudo-infants, 200 draws)"
          % (st, len(adults), n_inf), flush=True)
    for variant in ["ORIGINAL", "V1", "V2"]:
        aucs = []
        for _ in range(200):
            pseudo = list(rs.choice(adults, n_inf, replace=False))
            rest = [s for s in adults if s not in set(pseudo)]
            sub_ad = sub[sub.sample_name.isin(adults)]
            f, r = statistic(pseudo, rest, sub_ad, variant)
            if len(f) >= 5 and len(r) >= 10:
                aucs.append(mwu(f, r)[0])
        aucs = np.array([a for a in aucs if a == a])
        bias = np.median(aucs) - 0.5
        print("   %-9s null AUC %.3f [%.3f, %.3f]  bias %+.3f %s"
              % (variant, np.median(aucs), np.percentile(aucs, 2.5),
                 np.percentile(aucs, 97.5), bias,
                 "<-- BIASED" if abs(bias) > 0.05 else "calibrated"), flush=True)

print("\n=== real data, same code path ===", flush=True)
for st, sub in A.groupby("study_id"):
    inf = sub[sub.grp == "infant"]; adu = sub[sub.grp == "adult"]
    if inf.sample_name.nunique() < 5 or adu.sample_name.nunique() < 20: continue
    infs = sorted(inf.sample_name.unique()); adults = sorted(adu.sample_name.unique())
    line = "  study %-5s" % st
    for variant in ["ORIGINAL", "V1", "V2"]:
        f, r = statistic(infs, adults, sub, variant)
        auc, p = mwu(f, r)
        line += "  %s %.3f (p=%.1g)" % (variant, auc, p)
    print(line, flush=True)
