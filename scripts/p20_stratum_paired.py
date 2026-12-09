"""Paired contrasts between prevalence strata on the samples evaluable in all three.

Table S4 reports a matching accuracy per prevalence stratum, but the three strata do not
have the same denominator: a child whose detected set contains no common vOTU is evaluable
in the rare stratum and not in the common one. Comparing 70.1% against 31.2% across
different denominators is not a comparison of performance. This script restricts to the
child samples evaluable in all three strata and contrasts the strata on that fixed set,
pairing each sample with itself.

Two inferences are reported for each contrast and both treat the family as the unit, because
the fixed set holds 77 samples from only 25 families and a sample-level test would count
repeated sampling of one infant as independent evidence. The statistic is the family-weighted
difference: within each family the accuracy difference between the two strata is averaged over
that family's samples, and the statistic is the mean of those family values. The interval
resamples the families with replacement. The test is an exact paired permutation test over the
families: under the null the two strata are exchangeable within a family, so every assignment
of signs to the family differences is equally likely, and all 2^n sign patterns are enumerated
rather than sampled. Families whose two strata give the same accuracy contribute nothing, so
the smallest two-sided P the test can return is 2^(1-k) for k families with a non-zero
difference; that floor is reported alongside the P value.

A sample-level McNemar count is also written, as `correct_only_under_a` and
`correct_only_under_b`, but only as description. No P value is computed from it.

The script also recomputes the per-stratum accuracies from the deposited detection table
and asserts that they reproduce the deposited values, so the paired columns and the
per-stratum columns cannot drift apart.

Inputs  : data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv,
          tables/tableS4_stratum_matching.csv
Outputs : tables/tableS4_stratum_matching.csv (paired columns added in place)
          tables/tableS4_stratum_contrasts.csv (one row per pairwise contrast)
Usage   : python3 p20_stratum_paired.py [package_root] [B]
"""
import sys, os
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SEED = 20261201
BREADTH = 0.50
MIN_CHILD_DETECTIONS = 5
STRATA = ["rare", "uncommon", "common"]

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
D = D[D.run_accession.isin(set(MM[MM.depth_pass].run_accession)) & (D.covered_fraction >= BREADTH)]
MR = MM[(MM.role == "Mother") & MM.depth_pass]
CR = MM[(MM.role == "Child") & MM.depth_pass]
FAMS = sorted(set(MR.family) & set(CR.family))
ROLE = dict(zip(MM.run_accession, MM.role))
FAM = dict(zip(MM.run_accession, MM.family))

det = {r: set(g.votu) for r, g in D.groupby("run_accession")}
MOTHER = {f: set().union(*[det.get(r, set()) for r in MR.loc[MR.family == f].run_accession])
          for f in FAMS}
CHILD = {r: s for r, s in det.items()
         if ROLE.get(r) == "Child" and FAM.get(r) in FAMS and len(s) >= MIN_CHILD_DETECTIONS}

cnt = Counter(v for s in MOTHER.values() for v in s)
NF = len(FAMS)


def stratum(v):
    p = cnt[v] / NF
    return "rare" if p <= 0.10 else ("uncommon" if p <= 0.30 else "common")


def restrict(s):
    return ({r: {v for v in k if stratum(v) == s} for r, k in CHILD.items()},
            {f: {v for v in m if stratum(v) == s} for f, m in MOTHER.items()})


def hits(cset, mset):
    """Conservative top-one; a child is evaluable when its restricted set is non-empty."""
    out = {}
    for r, k in cset.items():
        if not k:
            continue
        sc = {}
        for f, m in mset.items():
            i = len(k & m)
            sc[f] = i / (len(k) + len(m) - i) if (k and m) else 0.0
        own = sc[FAM[r]]
        out[r] = int(sum(1 for f, v in sc.items() if f != FAM[r] and v >= own) == 0)
    return out


H = {s: hits(*restrict(s)) for s in STRATA}
FIXED = sorted(set(H["rare"]) & set(H["uncommon"]) & set(H["common"]))
FIXED_FAMS = sorted({FAM[r] for r in FIXED})
BY_FAM = {}
for r in FIXED:
    BY_FAM.setdefault(FAM[r], []).append(r)

T4 = pd.read_csv(os.path.join(ROOT, "tables/tableS4_stratum_matching.csv"))
dep = T4.set_index("Prevalence stratum")
for s in STRATA:
    got = 100 * np.mean([H[s][r] for r in FIXED])
    want = 100 * float(dep.loc[s, "Common-set top-1 accuracy"])
    assert abs(got - want) < 0.15, "%s: recomputed %.1f%% but deposited %.1f%%" % (s, got, want)
    assert int(dep.loc[s, "Evaluable child samples"]) == len(H[s]), \
        "%s: recomputed %d evaluable but deposited %s" % (s, len(H[s]), dep.loc[s, "Evaluable child samples"])
print("per-stratum accuracies reproduce the deposited table on %d samples from %d families"
      % (len(FIXED), len(FIXED_FAMS)), flush=True)

rng = np.random.default_rng(SEED)
rows = []
for a, b in [("rare", "common"), ("uncommon", "common"), ("rare", "uncommon")]:
    xa = np.array([H[a][r] for r in FIXED])
    xb = np.array([H[b][r] for r in FIXED])
    fam_d = np.array([np.mean([H[a][r] for r in BY_FAM[f]]) - np.mean([H[b][r] for r in BY_FAM[f]])
                      for f in FIXED_FAMS])
    boot = [fam_d[rng.integers(0, len(fam_d), len(fam_d))].mean() for _ in range(B)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # exact paired permutation over families: enumerate every sign pattern, do not sample
    totals = np.zeros(1)
    for v in fam_d:
        totals = np.concatenate([totals + v, totals - v])
    p = float((np.abs(totals) >= abs(fam_d.sum()) - 1e-12).mean())
    k_nonzero = int((fam_d != 0).sum())
    p_floor = 2.0 ** (1 - k_nonzero) if k_nonzero else 1.0
    gain = int(((xa == 1) & (xb == 0)).sum())
    loss = int(((xa == 0) & (xb == 1)).sum())
    rows.append(dict(
        contrast="%s vs %s" % (a, b), n_child_samples=len(FIXED), n_families=len(FIXED_FAMS),
        top1_a_pct=round(100 * xa.mean(), 1), top1_b_pct=round(100 * xb.mean(), 1),
        difference_sample_level_pp=round(100 * (xa.mean() - xb.mean()), 1),
        difference_pp=round(100 * fam_d.mean(), 1),
        ci_lo_pp=round(100 * lo, 1), ci_hi_pp=round(100 * hi, 1),
        n_families_nonzero=k_nonzero,
        exact_paired_P=float("%.3g" % p), p_floor=float("%.3g" % p_floor),
        correct_only_under_a=gain, correct_only_under_b=loss,
        test="exact paired permutation over families (all 2^n sign patterns)",
        ci_unit="family", B=B, seed=SEED))
    print("  %-20s family-weighted %+.1f pp (95%% CI %+.1f to %+.1f) | sample-level %+.1f pp | "
          "exact P = %.3g (floor %.2g, %d informative families)"
          % (rows[-1]["contrast"], rows[-1]["difference_pp"], rows[-1]["ci_lo_pp"],
             rows[-1]["ci_hi_pp"], rows[-1]["difference_sample_level_pp"], p, p_floor,
             k_nonzero), flush=True)

C = pd.DataFrame(rows)
C.to_csv(os.path.join(ROOT, "tables/tableS4_stratum_contrasts.csv"), index=False)

vs_common = {r["contrast"].split(" vs ")[0]: r for r in rows if r["contrast"].endswith("vs common")}
for col in ["Paired difference vs common (pp)", "Paired CI low (pp)", "Paired CI high (pp)",
            "Correct only in this stratum", "Correct only in common", "Paired exact P"]:
    T4[col] = np.nan
for i, s in enumerate(T4["Prevalence stratum"]):
    r = vs_common.get(s)
    if not r:
        continue
    T4.loc[i, "Paired difference vs common (pp)"] = r["difference_pp"]
    T4.loc[i, "Paired CI low (pp)"] = r["ci_lo_pp"]
    T4.loc[i, "Paired CI high (pp)"] = r["ci_hi_pp"]
    T4.loc[i, "Correct only in this stratum"] = r["correct_only_under_a"]
    T4.loc[i, "Correct only in common"] = r["correct_only_under_b"]
    T4.loc[i, "Paired exact P"] = r["exact_paired_P"]
T4.to_csv(os.path.join(ROOT, "tables/tableS4_stratum_matching.csv"), index=False)
print("\nwrote tables/tableS4_stratum_contrasts.csv and added paired columns to "
      "tables/tableS4_stratum_matching.csv")
