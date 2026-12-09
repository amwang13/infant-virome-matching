"""What kind of virus carries the family-specific signal.

The matching result says that rare viruses identify a family and common ones do not. It does
not say what those viruses are. This script asks two questions of the annotation that the
reference catalogue supplies for every vOTU: whether the prevalence strata differ in the
bacterial host their viruses are predicted to infect, and, within the rare stratum, which
hosts' viruses actually carry the within-family signal.

The second question needs the own-versus-unrelated contrast, not raw sharing. Mothers' viromes
are dominated by viruses of a few bacterial phyla, so a child virus of an abundant phylum is
more likely to be found in ANY adult. The statistic is therefore the excess: for each child
virus, whether the child's own mother carries it, minus the fraction of the 31 unrelated
mothers that carry it. A phylum whose viruses are simply common in adults has a large raw
sharing and a small excess.

The unit is the family. Within each family the excess is averaged over that family's child
samples and viruses, and inference is on those family values: the interval resamples families,
and the test is an exact paired permutation over the signs of the family values. All 2^k sign
patterns are enumerated when the number of informative families allows it, and sampled
otherwise; which was used is recorded in the output, as is the smallest two-sided P the test
can return for that number of informative families.

Usage : python3 scripts/p21_host_composition.py [package_root] [B_bootstrap]
Inputs: data/sample_by_votu_detections.csv.gz
        data/manifest_mother_child_matching.csv
        data/votu_annotation.csv.gz
Outputs: tables/tableS15_host_composition.csv
         source_data/_all/host_excess_by_family.csv

`data/votu_annotation.csv.gz` is the subset of the catalogue's own vOTU metadata table
(https://portal.nersc.gov/UHGV/metadata/votus_metadata.tsv) covering the 9,474 vOTUs that
appear in the deposited detection table, carrying the fields used here unchanged: predicted
host lineage, ICTV and catalogue taxonomy, lifestyle, genome length and CheckV quality.
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SEED = 20261208
MAX_EXACT = 24          # 2^24 sign patterns fit comfortably in memory; beyond this, sample
N_SAMPLED = 200000
RARE, UNCOMMON = 0.10, 0.30
BREADTH = 0.50
MIN_CHILD_SET = 5


def path(*p):
    return os.path.join(ROOT, *p)


D = pd.read_csv(path("data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(path("data/manifest_mother_child_matching.csv"))
ANN = pd.read_csv(path("data/votu_annotation.csv.gz")).set_index("votu")

D = D[D.run_accession.isin(set(MM[MM.depth_pass].run_accession)) & (D.covered_fraction >= BREADTH)]
MR = MM[(MM.role == "Mother") & MM.depth_pass]
CR = MM[(MM.role == "Child") & MM.depth_pass]
FAMS = sorted(set(MR.family) & set(CR.family))
FAM = dict(zip(MM.run_accession, MM.family))
ROLE = dict(zip(MM.run_accession, MM.role))

det = {r: set(g.votu) for r, g in D.groupby("run_accession")}
MOTHER = {f: set().union(*[det.get(r, set()) for r in MR.loc[MR.family == f].run_accession])
          for f in FAMS}
CHILD = {r: s for r, s in det.items()
         if ROLE.get(r) == "Child" and FAM.get(r) in FAMS and len(s) >= MIN_CHILD_SET}

carried = Counter(v for s in MOTHER.values() for v in s)
NF = len(FAMS)


def stratum(v):
    p = carried.get(v, 0) / NF
    return "rare" if p <= RARE else ("uncommon" if p <= UNCOMMON else "common")


def host_phylum(s):
    if not isinstance(s, str):
        return None
    for part in s.split(";"):
        if part.startswith("p__"):
            return part[3:]
    return None


HOST = {v: host_phylum(s) for v, s in ANN.host_lineage.items()}
STRAT = {v: stratum(v) for v in set(carried) | {v for s in CHILD.values() for v in s}}

# ---- part 1: does the composition of the prevalence strata differ ----
seen = sorted(STRAT)
comp = pd.DataFrame({"votu": seen})
comp["stratum"] = comp.votu.map(STRAT)
comp["host_phylum"] = comp.votu.map(HOST)
comp["lifestyle"] = comp.votu.map(ANN.lifestyle)
comp["genome_length"] = comp.votu.map(ANN.genome_length)
ct = pd.crosstab(comp.dropna(subset=["host_phylum"]).stratum,
                 comp.dropna(subset=["host_phylum"]).host_phylum)
ct = ct.loc[:, ct.sum(0) >= 40]
chi_host = stats.chi2_contingency(ct.values)
ct_life = pd.crosstab(comp.stratum, comp.lifestyle)
chi_life = stats.chi2_contingency(ct_life.values)
kw = stats.kruskal(*[comp.loc[comp.stratum == s, "genome_length"].dropna().values
                     for s in ["rare", "uncommon", "common"]])
print("composition of the prevalence strata")
print("  host phylum  chi-square P = %.3g on %d vOTUs" % (chi_host.pvalue, int(ct.values.sum())))
print("  lifestyle    chi-square P = %.3g" % chi_life.pvalue)
print("  length       Kruskal P    = %.3g (median kb %s)"
      % (kw.pvalue, {s: round(float(comp.loc[comp.stratum == s, "genome_length"].median()) / 1e3, 1)
                     for s in ["rare", "uncommon", "common"]}))

# ---- part 2: within the rare stratum, which hosts carry the within-family excess ----
rows = []
for run, kset in CHILD.items():
    f = FAM[run]
    others = [g for g in FAMS if g != f]
    for v in kset:
        if STRAT.get(v) != "rare":
            continue
        h = HOST.get(v)
        if not h:
            continue
        own = 1.0 if v in MOTHER[f] else 0.0
        unrel = np.mean([1.0 if v in MOTHER[g] else 0.0 for g in others])
        rows.append((f, run, v, h, own, unrel, own - unrel))
E = pd.DataFrame(rows, columns=["family", "run", "votu", "host_phylum",
                                "own", "unrelated", "excess"])
os.makedirs(path("source_data/_all"), exist_ok=True)
fam_mean = E.groupby(["host_phylum", "family"]).excess.mean().reset_index()
fam_mean.to_csv(path("source_data/_all/host_excess_by_family.csv"), index=False)

rng = np.random.default_rng(SEED)
out = []
for h, grp in fam_mean.groupby("host_phylum"):
    d = grp.excess.values
    if len(d) < 15:
        continue
    k = int((d != 0).sum())
    if k <= MAX_EXACT:
        totals = np.zeros(1)
        for x in d:
            totals = np.concatenate([totals + x, totals - x])
        p = float((np.abs(totals) >= abs(d.sum()) - 1e-12).mean())
        mode, n_draws = "exact enumeration", int(2 ** len(d))
    else:
        signs = rng.choice([-1.0, 1.0], size=(N_SAMPLED, len(d)))
        draws = signs @ d
        p = float((1 + (np.abs(draws) >= abs(d.sum()) - 1e-12).sum()) / (N_SAMPLED + 1))
        mode, n_draws = "sampled sign patterns", N_SAMPLED
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    sub = E[E.host_phylum == h]
    out.append(dict(
        host_phylum=h, n_families=len(d), n_informative_families=k,
        n_child_virus_observations=len(sub), n_votus=int(sub.votu.nunique()),
        own_mother_pct=round(100 * sub.own.mean(), 1),
        unrelated_mother_pct=round(100 * sub.unrelated.mean(), 2),
        excess=round(float(d.mean()), 4),
        ci_lo=round(float(np.percentile(boot, 2.5)), 4),
        ci_hi=round(float(np.percentile(boot, 97.5)), 4),
        exact_P=float("%.3g" % p),
        p_floor=float("%.3g" % (2.0 ** (1 - k) if k else 1.0)),
        test=mode, n_sign_patterns=n_draws, B=B, seed=SEED, ci_unit="family"))
T = pd.DataFrame(out).sort_values("excess", ascending=False)
os.makedirs(path("tables"), exist_ok=True)
T.to_csv(path("tables/tableS15_host_composition.csv"), index=False)
print("\nwithin the rare stratum, own-minus-unrelated excess by predicted host phylum")
print(T[["host_phylum", "n_families", "n_child_virus_observations", "own_mother_pct",
         "unrelated_mother_pct", "excess", "ci_lo", "ci_hi", "exact_P", "p_floor",
         "test"]].to_string(index=False))
print("\nwrote tables/tableS15_host_composition.csv and "
      "source_data/_all/host_excess_by_family.csv")
