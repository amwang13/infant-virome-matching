"""Regenerate the family-level consensus inference reported in the paper.

Two aggregation orders are available from the same comparison table and they give different
values. The reported statistic is the first; the second is supplied alongside it so that the
difference is visible rather than implicit.

  A (reported)  Within each family, pool every own-mother and every unrelated-mother comparison
                across that family's child samples and genomes, take the median of each arm, and
                difference them. The family statistic is the median of those 24 differences.
  B             Take one difference per child sample first, then the median within a family, then
                the median across families.

A pools comparisons before any median is taken, so a family contributing five child samples and
many genomes weights those comparisons individually; B gives each child sample equal weight and
then each family equal weight. Neither is wrong, but only A reproduces the reported value, and
the two differ by about 0.003 here.

The permutation reassigns which mother family is the target and recomputes the whole statistic,
including which comparisons count as own-mother, inside every draw. Families with no eligible
comparison under a given assignment drop out of that draw, and the number of evaluable families
is recorded per draw so that a draw resting on fewer families is visible.

Inputs  : strain_polymorphic.csv, strain_poly_per_child.csv
Outputs : strain_family_level.csv, strain_family_summary.json, strain_family_null.csv
Usage   : python3 build_consensus_family_inference.py [source_data/_all]
"""
import sys, os, json
import numpy as np
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "source_data/_all"
B = 2000
SEED = 20260813

AP = pd.read_csv(os.path.join(SRC, "strain_polymorphic.csv"))
PCP = pd.read_csv(os.path.join(SRC, "strain_poly_per_child.csv"))
fams = sorted(AP.family.unique())


def family_contrast(assign):
    """Aggregation A under an arbitrary family -> target-mother assignment."""
    per = {}
    for f in fams:
        d = AP[AP.family == f]
        tgt = assign[f]
        own = d[d.mother_family == tgt].agreement
        unrel = d[d.mother_family != tgt].agreement
        if len(own) and len(unrel):
            per[f] = float(own.median() - unrel.median())
    value = float(np.median(list(per.values()))) if per else float("nan")
    return value, per


observed, per_family = family_contrast({f: f for f in fams})

rs = np.random.RandomState(SEED)
null, evaluable = [], []
for _ in range(B):
    v, p = family_contrast(dict(zip(fams, rs.permutation(fams))))
    if v == v:
        null.append(v)
        evaluable.append(len(p))
null = np.array(null)
p_emp = float((1 + (null >= observed).sum()) / (len(null) + 1))

# aggregation B, for comparison, plus the per-family arms
FAM = (PCP.groupby("family")
          .agg(delta_per_child_median=("delta", "median"), n_samples=("run", "count"),
               own=("own", "median"), unrelated=("unrelated", "median"))
          .reset_index())
FAM["delta_pooled"] = FAM.family.map(per_family)
FAM = FAM[["family", "n_samples", "own", "unrelated", "delta_pooled", "delta_per_child_median"]]
FAM.to_csv(os.path.join(SRC, "strain_family_level.csv"), index=False)
# np.save would append .npy and write a binary file under a .csv name; the Fig 3 builder
# reads this as a table with a draw index and a null_contrast column.
pd.DataFrame({"draw": np.arange(1, len(null) + 1), "null_contrast": null}).to_csv(
        os.path.join(SRC, "strain_family_null.csv"), index=False)

summary = dict(
    aggregation="A: pool within-family comparisons, then median across families",
    contrast=float(observed),
    contrast_per_child_aggregation=float(FAM.delta_per_child_median.median()),
    contrast_sample_level=float(PCP.delta.median()),
    n_families=int(len(per_family)),
    n_positive=int(sum(1 for v in per_family.values() if v > 0)),
    n_child_samples=int(len(PCP)),
    n_samples_positive=int((PCP.delta > 0).sum()),
    null_median=float(np.median(null)),
    null_lo=float(np.percentile(null, 2.5)),
    null_hi=float(np.percentile(null, 97.5)),
    p_empirical=p_emp, B=int(len(null)),
    evaluable_families_min=int(min(evaluable)), evaluable_families_median=int(np.median(evaluable)),
    seed=SEED,
)
json.dump(summary, open(os.path.join(SRC, "strain_family_summary.json"), "w"), indent=1)

print("aggregation A (reported) %.7f | aggregation B %.7f | sample level %.7f"
      % (summary["contrast"], summary["contrast_per_child_aggregation"],
         summary["contrast_sample_level"]))
print("families %d (%d positive) | child samples %d (%d positive)"
      % (summary["n_families"], summary["n_positive"],
         summary["n_child_samples"], summary["n_samples_positive"]))
print("null %.4f [%.4f, %.4f] | P=%.4f | B=%d | evaluable families per draw: min %d median %d"
      % (summary["null_median"], summary["null_lo"], summary["null_hi"], summary["p_empirical"],
         summary["B"], summary["evaluable_families_min"], summary["evaluable_families_median"]))
