"""Closed-set matching accuracy as a function of the coverage-breadth threshold required
for a detection, each threshold against its own family-label permutation null.

Two accuracy columns are reported per threshold. The first uses every child sample that
remains evaluable at that threshold, so its denominator shrinks as the threshold rises and
a fall in accuracy can be sample loss rather than a threshold effect. The second fixes the
sample set to those evaluable at every threshold, so the comparison is like-for-like.

The permutation relabels which mother is the true one and leaves detection, eligibility and
the candidate panel untouched, so observed and null share a denominator at every threshold.
Observed counts, valid draw counts and exceedance counts are all recorded, and the P value
is computed as (1 + exceedances) / (draws + 1); no reported P can be smaller than the floor
that draw count permits.

Inputs  : data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv
Outputs : tables/tableS2_breadth_sweep.csv
Usage   : python3 p18_breadth_sweep.py [package_root] [B]
"""
import sys, os
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SEED = 20261117
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]
MIN_CHILD_DETECTIONS = 5

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
dp = set(MM[MM.depth_pass].run_accession)
D = D[D.run_accession.isin(dp)]
mother_runs = MM[(MM.role == "Mother") & MM.depth_pass]
child_runs = MM[(MM.role == "Child") & MM.depth_pass]
PAIRED = sorted(set(mother_runs.family) & set(child_runs.family))
role = dict(zip(MM.run_accession, MM.role))
fam_of = dict(zip(MM.run_accession, MM.family))


def sets_at(t):
    d = D[D.covered_fraction >= t]
    det = {r: set(g.votu) for r, g in d.groupby("run_accession")}
    mothers = {f: set().union(*[det.get(r, set()) for r in
                                mother_runs.loc[mother_runs.family == f, "run_accession"]])
               for f in PAIRED}
    kids = {r: s for r, s in det.items()
            if role.get(r) == "Child" and fam_of.get(r) in mothers and len(s) >= MIN_CHILD_DETECTIONS}
    return mothers, kids


def top1(mothers, kids, assign, restrict=None):
    """Conservative top-one accuracy: a tie with any other mother counts as a failure."""
    ok = n = 0
    for run, k in kids.items():
        if restrict is not None and run not in restrict:
            continue
        tgt = assign[fam_of[run]]
        sc = {f: (len(k & s) / len(k | s) if (k | s) else 0.0) for f, s in mothers.items()}
        own = sc[tgt]
        n += 1
        if all(v < own for f, v in sc.items() if f != tgt):
            ok += 1
    return ok, n


LEVELS = {t: sets_at(t) for t in THRESHOLDS}
COMMON = set.intersection(*[set(k) for _, k in LEVELS.values()])

rs = np.random.RandomState(SEED)
rows = []
for t in THRESHOLDS:
    mothers, kids = LEVELS[t]
    ident = {f: f for f in mothers}
    ok, n = top1(mothers, kids, ident)
    ok_c, n_c = top1(mothers, kids, ident, restrict=COMMON)
    fams = sorted(mothers)
    # Two nulls, because the table reports two accuracies. The shrinking-denominator
    # accuracy is tested against permutations of the samples evaluable at this threshold;
    # the fixed-set accuracy is tested against permutations restricted to the same fixed
    # set. Testing a fixed-set accuracy against a shrinking-denominator null would compare
    # quantities computed on different samples.
    null, null_c = [], []
    for _ in range(B):
        a = dict(zip(fams, rs.permutation(fams)))
        null.append(top1(mothers, kids, a)[0] / n)
        null_c.append(top1(mothers, kids, a, restrict=COMMON)[0] / n_c)
    null, null_c = np.array(null), np.array(null_c)
    n_extreme = int((null >= ok / n).sum())
    n_extreme_c = int((null_c >= ok_c / n_c).sum())
    rows.append(dict(
        breadth_threshold="%d%%" % int(t * 100),
        n_samples_evaluable=n, n_families_evaluable=len({fam_of[r] for r in kids}),
        n_mothers=len(mothers),
        median_child_richness=int(np.median([len(s) for s in kids.values()])),
        top1_correct=ok, top1_evaluable_pct=round(100 * ok / n, 1),
        n_common_set=n_c, top1_common_set_correct=ok_c,
        top1_common_set_pct=round(100 * ok_c / n_c, 1),
        null_common_median_pct=round(100 * float(np.median(null_c)), 1),
        n_null_common_at_least_as_extreme=n_extreme_c,
        p_common_empirical=round(float((1 + n_extreme_c) / (len(null_c) + 1)), 5),
        null_median_pct=round(100 * float(np.median(null)), 1),
        null_upper_pct=round(100 * float(np.percentile(null, 97.5)), 1),
        B=int(len(null)), n_null_at_least_as_extreme=n_extreme,
        p_empirical=round(float((1 + n_extreme) / (len(null) + 1)), 5),
        p_floor=round(float(1.0 / (len(null) + 1)), 5), seed=SEED))
    print("  %s  evaluable %3d -> %3d/%3d = %.1f%% | common-set %3d -> %.1f%% | null %.1f%% | "
          "%d/%d draws >= obs | P = %.5f"
          % (rows[-1]["breadth_threshold"], n, ok, n, 100 * ok / n, n_c,
             rows[-1]["top1_common_set_pct"], rows[-1]["null_median_pct"],
             n_extreme, len(null), rows[-1]["p_empirical"]), flush=True)

T = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
T.to_csv(os.path.join(ROOT, "tables/tableS2_breadth_sweep.csv"), index=False)
print("\nwrote tables/tableS2_breadth_sweep.csv | common evaluable set: %d samples" % len(COMMON),
      flush=True)
