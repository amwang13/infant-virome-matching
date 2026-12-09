"""Does the identification result depend on defining rarity with the same mothers it is scored against?

The reviewer's objection: the prevalence stratum of a vOTU is computed over all 32 candidate
mothers, and the ranking is then evaluated against those same 32 mothers. A virus that is "rare
among these mothers" is by construction carried by few of them, so a low unrelated-pair
background is partly definitional.

Three variants, all scored with the same conservative tie rule (any mother scoring >= the true
mother counts against it):

  all32   prevalence over all 32 mothers                        (as published)
  lofo    when scoring child family f, prevalence over the      (removes f's own mother from
          other 31 mothers only                                  the definition)
  nopair  when scoring child family f against mother g,         (removes both endpoints)
          prevalence over the 30 mothers excluding f and g

For each variant: top-1/3/5 accuracy, median rank, and a family-label permutation null computed
under that same variant, so observed and null are always comparable.

Usage: python3 F1_lofo_prevalence.py <profdir> <meta.tsv> [B]
"""
import sys, glob, os
from collections import Counter
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
MAXPREV = 0.30   # the stratum boundary the published ranking used

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
M = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
det = {r: set(g.votu) for r, g in D.groupby("run_accession")}
M = M[M.depth_pass & M.run_accession.isin(det)]
mom = M[M.role == "Mother"]; kid = M[M.role == "Child"]
fams = sorted(set(mom.family) & set(kid.family))
MOM = {f: set().union(*[det[r] for r in mom.loc[mom.family == f, "run_accession"]]) for f in fams}
KID = [(f, r) for f, r in zip(kid.family, kid.run_accession) if f in fams and len(det[r]) >= 5]
print("families %d | child samples %d | B %d" % (len(fams), len(KID), B), flush=True)

NF = len(fams)
carriers = {}                                  # vOTU -> set of mother families carrying it
for f in fams:
    for g in MOM[f]:
        carriers.setdefault(g, set()).add(f)

def eligible(votu, exclude):
    """Is this vOTU below the prevalence cutoff, with `exclude` families removed from the panel?

    `exclude` is a frozenset, so the denominator is reduced once per distinct family however
    many times that family appears as an endpoint.
    """
    exclude = frozenset(exclude)
    c = carriers.get(votu, ())
    n_panel = NF - len(exclude)
    n_carry = len(set(c) - exclude)
    return n_panel > 0 and (n_carry / n_panel) <= MAXPREV

def jac(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0

def rank_row(child_fam, kset, true_fam, variant):
    """Rank all mothers for one child sample; return the conservative rank of `true_fam`.

    Exclusions are keyed to `true_fam`, the mother family currently assigned as the target,
    not to the child's original family. Under permutation the assignment changes, so the
    eligibility filter must change with it or the null is computed under a different design
    from the observed statistic. Excluded families are deduplicated before the panel is
    sized, so excluding the same family twice cannot shrink the prevalence denominator.
    """
    if variant == "all32":
        ks = {g for g in kset if eligible(g, frozenset())}
        scores = {g: jac(ks, MOM[g]) for g in fams}
    elif variant == "lofo":
        ex = frozenset((true_fam,))
        ks = {g for g in kset if eligible(g, ex)}
        scores = {g: jac(ks, MOM[g]) for g in fams}
    else:                                       # nopair: exclude both endpoints per comparison
        scores = {}
        for g in fams:
            ex = frozenset((true_fam, g))
            ks = {v for v in kset if eligible(v, ex)}
            scores[g] = jac(ks, MOM[g])
    own = scores[true_fam]
    nge = sum(1 for g, v in scores.items() if g != true_fam and v >= own)
    return nge + 1                              # ties count against the true mother

def evaluate(assign, variant):
    ranks = np.array([rank_row(f, det[r], assign[f], variant) for f, r in KID])
    return dict(top1=float((ranks == 1).mean()), top3=float((ranks <= 3).mean()),
                top5=float((ranks <= 5).mean()), median_rank=float(np.median(ranks)))

ident = {f: f for f in fams}
out = []
for variant in ("all32", "lofo", "nopair"):
    obs = evaluate(ident, variant)
    rs = np.random.RandomState(20260814)
    null = {k: [] for k in ("top1", "top3", "top5")}
    for _ in range(B):
        perm = dict(zip(fams, rs.permutation(fams)))
        v = evaluate(perm, variant)
        for k in null:
            null[k].append(v[k])
    row = dict(variant=variant, **{("obs_" + k): obs[k] for k in obs})
    for k in null:
        a = np.array(null[k])
        row["null_" + k] = float(np.median(a))
        row["n_null_" + k] = int(len(a))
        row["n_extreme_" + k] = int((a >= obs[k]).sum())
        row["p_" + k] = float((1 + (a >= obs[k]).sum()) / (len(a) + 1))
    row["seed"] = 20260814
    out.append(row)
    print("  %-7s top1 %.3f (null %.3f, P=%.4f) | top3 %.3f | top5 %.3f | median rank %.1f"
          % (variant, obs["top1"], row["null_top1"], row["p_top1"], obs["top3"], obs["top5"],
             obs["median_rank"]), flush=True)

R = pd.DataFrame(out)
OUT = os.path.join(ROOT, "source_data/_all/lofo_prevalence_030.csv")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
R.to_csv(OUT, index=False)
print("\nwrote %s" % OUT, flush=True)
print("top-1 accuracy across variants: %s" % [round(x, 4) for x in R.obs_top1], flush=True)
print("all variants above their own null: %s" % bool((R.obs_top1 > R.null_top1).all()), flush=True)
