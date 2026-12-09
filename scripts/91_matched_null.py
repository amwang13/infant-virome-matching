"""Decisive test for the infant claim: a covariate-matched null.

Last round I subtracted null AUC from real AUC. That is not a valid operation —
AUC differences are not additive. The correct test is to put the real AUC inside the
null distribution and read an empirical p.

The null must also match what infants actually are. Pseudo-infants drawn at random
from adults have adult-typical richness and depth. If the statistic responds to
richness (it does — it is a median over a carried set), a random-adult null cannot
separate "infant" from "carries fewer vOTUs". So each pseudo-infant is matched to a
real infant on log richness and log depth.

If infants still fall below a richness- and depth-matched null in both studies, the
claim survives every objection raised so far.
"""
import sys, numpy as np, pandas as pd
from math import erfc, sqrt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
A = pd.read_pickle(f"{OUT}/_A.pkl")
rs = np.random.RandomState(20260811)

def mwu(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3: return np.nan
    allv = np.concatenate([a, b]); rk = pd.Series(allv).rank().values
    U = rk[:n1].sum() - n1*(n1+1)/2
    return U/(n1*n2)

def statistic(focal, ref, g_by_s, variant):
    n_ref = len(ref)
    idx = sorted(set().union(*[g_by_s[s] for s in ref]))
    cnt = pd.Series(0.0, index=idx)
    for s in ref:
        for g in g_by_s[s]:
            if g in cnt.index: cnt[g] += 1
    pool = set(cnt.index)

    def score(s, loo):
        own = g_by_s[s]
        if variant == "ORIGINAL" and loo:
            l = cnt.copy()
            for g in own:
                if g in l.index: l[g] -= 1
            l = l/(n_ref-1)
            g_ = [x for x in own if x in l.index and l[x] > 0]
            return float(np.median(l[g_])) if len(g_) >= 5 else np.nan
        g_ = [x for x in own if x in pool]
        if len(g_) < 5: return np.nan
        if loo:
            l = cnt.copy()
            for g in own:
                if g in l.index: l[g] -= 1
            return float(np.median((l/(n_ref-1))[g_]))
        return float(np.median((cnt/n_ref)[g_]))

    f = [score(s, False) for s in focal]
    r = [score(s, True) for s in ref]
    return (np.array([x for x in f if x == x]), np.array([x for x in r if x == x]))

B = 500
for st, sub in A.groupby("study_id"):
    inf = sub[sub.grp == "infant"]; adu = sub[sub.grp == "adult"]
    if inf.sample_name.nunique() < 5 or adu.sample_name.nunique() < 40: continue
    g_by_s = sub.groupby("sample_name").genome.apply(set)
    meta = sub.groupby("sample_name").agg(rich=("genome", "nunique"),
                                          dep=("ldepth", "first"),
                                          grp=("grp", "first")).reset_index()
    meta["lr"] = np.log10(meta["rich"])
    infs = meta[meta.grp == "infant"]
    adus = meta[meta.grp == "adult"].dropna(subset=["dep"])
    if len(infs) < 5 or len(adus) < 40: continue

    print("\n=== study %s ===" % st, flush=True)
    print("  infants n=%d  richness med %.0f  depth med %.2f"
          % (len(infs), infs["rich"].median(), infs["dep"].median()), flush=True)
    print("  adults  n=%d  richness med %.0f  depth med %.2f"
          % (len(adus), adus["rich"].median(), adus["dep"].median()), flush=True)

    # standardise covariates on the adult pool for distance
    mu_r, sd_r = adus.lr.mean(), adus.lr.std()
    mu_d, sd_d = adus.dep.mean(), adus.dep.std()
    inf_z = np.column_stack([(infs.lr - mu_r)/sd_r, (infs.dep - mu_d)/sd_d])
    adu_z = np.column_stack([(adus.lr - mu_r)/sd_r, (adus.dep - mu_d)/sd_d])
    adu_names = adus.sample_name.values

    for variant in ["ORIGINAL", "V1"]:
        f, r = statistic(list(infs.sample_name), list(adus.sample_name), g_by_s, variant)
        real = mwu(f, r)
        null, bal = [], []
        for _ in range(B):
            chosen, used = [], set()
            for i in range(len(inf_z)):
                d = np.sqrt(((adu_z - inf_z[i])**2).sum(axis=1))
                order = np.argsort(d)
                for j in order:
                    if adu_names[j] not in used:
                        # randomise among the 3 nearest still-free adults
                        cands = [k for k in order[:12] if adu_names[k] not in used][:3]
                        pick = cands[rs.randint(len(cands))] if cands else j
                        used.add(adu_names[pick]); chosen.append(adu_names[pick]); break
            rest = [s for s in adu_names if s not in used]
            if len(rest) < 20: continue
            fz, rz = statistic(chosen, rest, g_by_s, variant)
            a = mwu(fz, rz)
            if a == a:
                null.append(a)
                ch = adus.set_index("sample_name").loc[chosen]
                bal.append((ch["rich"].median(), ch["dep"].median()))
        null = np.array(null)
        p_lo = (1 + (null <= real).sum())/(len(null) + 1)
        br, bd = np.median([x[0] for x in bal]), np.median([x[1] for x in bal])
        print("  %-9s real %.3f | matched null %.3f [%.3f, %.3f] (B=%d) | p(real<=null)=%.4f"
              % (variant, real, np.median(null), np.percentile(null, 2.5),
                 np.percentile(null, 97.5), len(null), p_lo), flush=True)
        print("            pseudo-infant richness med %.0f (infants %.0f) | depth %.2f (infants %.2f)"
              % (br, infs["rich"].median(), bd, infs["dep"].median()), flush=True)
