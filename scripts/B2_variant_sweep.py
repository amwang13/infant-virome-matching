"""Q1 variant sweep with an explicit degeneracy check on every null.

Two things this version fixes over the first attempt:

1. Speed. The greedy match is vectorized (a running mask instead of a Python list
   comprehension per candidate), and the reference prevalence counts are computed once
   per (study, reference-set) rather than rebuilt inside the scoring function.

2. Auditability of the null itself. A reviewer flagged that a deterministic matching
   rule would make all B replicates identical, giving a null with zero width and a
   meaningless P. Randomised greedy order should prevent that, but "should" is not
   evidence, so every row now reports n_unique_null — the number of DISTINCT null
   values drawn. A row with n_unique_null == 1 is degenerate by inspection and its P
   is not interpretable; the script says so rather than quietly reporting the number.

Grid: inclusion in {keep_all, drop_single, min2} x matching in {both, rich_only,
depth_only, none}. The matching='none' rows are the calibration test — pseudo-infants
drawn at random from adults, where the true value is 0.5 by construction.
"""
import sys, os
import numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 300
A = pd.read_pickle(f"{OUT}/_A.pkl")
rs = np.random.RandomState(20260811)
CSV = os.path.join(OUT, "q1_variant_sweep.csv")

def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3: return np.nan
    rk = pd.Series(np.concatenate([a, b])).rank().values
    return (rk[:n1].sum() - n1*(n1+1)/2)/(n1*n2)

rows = []
for st, sub in A.groupby("study_id"):
    if sub[sub.grp == "infant"].sample_name.nunique() < 5: continue
    if sub[sub.grp == "adult"].sample_name.nunique() < 40: continue

    # dense sample x vOTU incidence, so scoring is array arithmetic
    names = sorted(sub.sample_name.unique())
    votus = sorted(sub.genome.unique())
    ni, nv = {s: i for i, s in enumerate(names)}, {g: i for i, g in enumerate(votus)}
    X = np.zeros((len(names), len(votus)), dtype=bool)
    X[sub.sample_name.map(ni).values, sub.genome.map(nv).values] = True

    meta = (sub.groupby("sample_name")
               .agg(rich=("genome", "nunique"), dep=("ldepth", "first"), grp=("grp", "first"))
               .reindex(names).reset_index())
    meta["lr"] = np.log10(meta["rich"])
    inf_i = np.array([ni[s] for s in meta.loc[meta.grp == "infant", "sample_name"]])
    adu_i = np.array([ni[s] for s in meta.loc[(meta.grp == "adult") & meta.dep.notna(), "sample_name"]])
    if len(inf_i) < 5 or len(adu_i) < 40: continue

    lr, dp = meta.lr.values, meta.dep.values
    mu_r, sd_r = lr[adu_i].mean(), lr[adu_i].std()
    mu_d, sd_d = dp[adu_i].mean(), dp[adu_i].std()
    Z = np.column_stack([(lr - mu_r)/sd_r, (dp - mu_d)/sd_d])

    def score(focal, ref, inclusion):
        """median reference-prevalence of each focal sample's vOTUs.
        focal scored on the full reference panel; ref members leave-one-out."""
        n_ref = len(ref)
        cnt = X[ref].sum(0).astype(float)
        refset = set(int(x) for x in ref)
        out = []
        for s in focal:
            s = int(s)
            own = np.flatnonzero(X[s])
            if own.size == 0: continue
            inref = s in refset
            c = cnt[own] - (1.0 if inref else 0.0)
            d = (n_ref - 1) if inref else n_ref
            p = c/max(d, 1)
            if inclusion == "drop_single":   keep = p[p > 0]
            elif inclusion == "min2":        keep = p[cnt[own] >= 2]
            else:                            keep = p
            if keep.size >= 5: out.append(float(np.median(keep)))
        return np.array(out)

    def score_ref(ref, inclusion):
        n_ref = len(ref)
        cnt = X[ref].sum(0).astype(float)
        out = []
        for s in ref:
            own = np.flatnonzero(X[int(s)])
            if own.size == 0: continue
            p = (cnt[own] - 1.0)/(n_ref - 1)
            if inclusion == "drop_single":   keep = p[p > 0]
            elif inclusion == "min2":        keep = p[cnt[own] >= 2]
            else:                            keep = p
            if keep.size >= 5: out.append(float(np.median(keep)))
        return np.array(out)

    def draw(matching, k):
        if matching == "none":
            return rs.choice(adu_i, min(k, len(adu_i)), replace=False)
        free = np.ones(len(adu_i), bool)
        picks = []
        for i in rs.permutation(len(inf_i)):        # randomised assignment order
            t = Z[inf_i[i]]
            if matching == "rich_only":    d = (Z[adu_i, 0] - t[0])**2
            elif matching == "depth_only": d = (Z[adu_i, 1] - t[1])**2
            else:                          d = ((Z[adu_i] - t)**2).sum(1)
            d = np.where(free, d, np.inf)
            j = int(np.argmin(d))
            free[j] = False; picks.append(adu_i[j])
        return np.array(picks)

    print("\n=== study %s | infants %d rich %.0f | adults %d rich %.0f ==="
          % (st, len(inf_i), meta.loc[meta.grp == "infant", "rich"].median(),
             len(adu_i), meta.iloc[adu_i]["rich"].median()), flush=True)

    for inclusion in ["keep_all", "drop_single", "min2"]:
        fi = score(inf_i, adu_i, inclusion)
        fa = score_ref(adu_i, inclusion)
        print("    [trace] %s fi=%d fa=%d" % (inclusion, len(fi), len(fa)), flush=True)
        if len(fi) < 5 or len(fa) < 20: continue
        obs = auc(fi, fa)
        for matching in ["both", "rich_only", "depth_only", "none"]:
            null, mr, md = [], [], []
            for _ in range(B):
                ps = draw(matching, len(inf_i))
                rest = np.setdiff1d(adu_i, ps)
                if len(rest) < 20: continue
                v = auc(score(ps, rest, inclusion), score_ref(rest, inclusion))
                if v == v:
                    null.append(v)
                    mr.append(float(np.median(meta.iloc[ps]["rich"])))
                    md.append(float(np.median(meta.iloc[ps]["dep"])))
            print("    [trace] %s/%s null=%d" % (inclusion, matching, len(null)), flush=True)
            if len(null) < 30: continue
            null = np.array(null)
            nuq = len(np.unique(np.round(null, 6)))
            rows.append(dict(
                study=int(st), inclusion=inclusion, matching=matching,
                n_infant=len(fi), n_adult=len(fa), observed=round(float(obs), 4),
                null_median=round(float(np.median(null)), 4),
                null_lo=round(float(np.percentile(null, 2.5)), 4),
                null_hi=round(float(np.percentile(null, 97.5)), 4),
                gap=round(float(obs - np.median(null)), 4),
                p_empirical=round(float((1 + (null <= obs).sum())/(len(null)+1)), 4),
                B=len(null), n_unique_null=nuq,
                degenerate=bool(nuq == 1),
                infant_richness=int(meta.loc[meta.grp == "infant", "rich"].median()),
                null_richness=int(np.median(mr)),
                infant_depth=round(float(meta.loc[meta.grp == "infant", "dep"].median()), 2),
                null_depth=round(float(np.median(md)), 2)))
            pd.DataFrame(rows).to_csv(CSV, index=False)     # incremental, so progress is visible
            flag = "  <-- DEGENERATE, P not interpretable" if nuq == 1 else ""
            print("  %-12s %-10s obs %.3f | null %.3f [%.3f,%.3f] | gap %+.3f | p %.4f | uniq %d/%d%s"
                  % (inclusion, matching, obs, np.median(null), np.percentile(null, 2.5),
                     np.percentile(null, 97.5), obs - np.median(null),
                     (1 + (null <= obs).sum())/(len(null)+1), nuq, len(null), flag), flush=True)

R = pd.DataFrame(rows)
R.to_csv(CSV, index=False)
print("\nwrote %s: %d rows" % (CSV, len(R)), flush=True)
print("\n=== degeneracy audit ===", flush=True)
print("  rows with a single distinct null value: %d of %d" % (int(R.degenerate.sum()), len(R)), flush=True)
print("  min distinct null values across rows: %d" % int(R.n_unique_null.min()), flush=True)
print("\n=== calibration (matching='none'; truth is 0.500) ===", flush=True)
for _, r in R[R.matching == "none"].iterrows():
    print("  study %d %-12s null %.3f  bias %+.3f" % (r.study, r.inclusion, r.null_median,
                                                      r.null_median - 0.5), flush=True)
mm = R[(R.matching == "both") & (~R.degenerate)]
print("\n=== matched rows ===", flush=True)
print("  gaps %s" % [float(x) for x in mm.gap], flush=True)
print("  all negative %s | max p %.4f" % (bool((mm.gap < 0).all()),
                                          float(mm.p_empirical.max()) if len(mm) else float("nan")), flush=True)
