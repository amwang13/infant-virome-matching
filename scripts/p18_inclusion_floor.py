"""Sensitivity of the closed-set matching result to the minimum-detection floor.

The sweep starts from the complete eligible population -- every depth-passing child run in
a family that also has a depth-passing mother, 131 samples -- and applies the detection
threshold afterwards, so the retention at each threshold is measured against the population
rather than against an already-selected analysis set.

Samples with no detection at all admit two defensible treatments and both are reported:

  exclude  drop them; the denominator is the samples that remain
  rank32   keep them and count each as a failure at the worst possible rank, which is the
           number of candidate mothers

Whichever rule is in force is applied inside every permutation as well, so observed and
null always share a denominator. Ties count against the true mother throughout.

Inputs  : data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv
Outputs : tables/tableS9_inclusion_floor.csv
Usage   : python3 p18_inclusion_floor.py [package_root] [B]
"""
import sys, os
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SEED = 20261116
THRESHOLDS = [0, 1, 2, 3, 5, 10, 20, 40]

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
det = {r: set(g.votu) for r, g in D.groupby("run_accession")}

mother_runs = MM[(MM.role == "Mother") & MM.depth_pass]
child_runs = MM[(MM.role == "Child") & MM.depth_pass]
FAMS = sorted(set(mother_runs.family) & set(child_runs.family))
MOTHER = {f: set().union(*[det.get(r, set()) for r in
                           mother_runs.loc[mother_runs.family == f, "run_accession"]])
          for f in FAMS}
# the complete eligible population: every depth-passing child run in a paired family,
# including those with no detection at all
POP = [(r.run_accession, r.family, det.get(r.run_accession, set()))
       for _, r in child_runs.iterrows() if r.family in MOTHER]
print("eligible child samples %d in %d families | zero-detection samples %d"
      % (len(POP), len({f for _, f, _ in POP}), sum(1 for _, _, s in POP if not s)), flush=True)


def jac(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def accuracy(rows, assign, zero_rule):
    """Correct matches and denominator under one threshold and one all-zero rule."""
    ok = n = 0
    for _, fam, k in rows:
        tgt = assign[fam]
        if not k:
            if zero_rule == "exclude":
                continue
            n += 1              # rank32: kept, and cannot be correct
            continue
        sc = {f: jac(k, s) for f, s in MOTHER.items()}
        own = sc[tgt]
        n += 1
        if all(v < own for f, v in sc.items() if f != tgt):
            ok += 1
    return ok, n


rs = np.random.RandomState(SEED)
ident = {f: f for f in FAMS}
rows = []
for thr in THRESHOLDS:
    sub = [(r, f, s) for r, f, s in POP if len(s) >= thr]
    for zero_rule in (["exclude", "rank32"] if thr == 0 else ["exclude"]):
        ok, n = accuracy(sub, ident, zero_rule)
        null = []
        for _ in range(B):
            a = dict(zip(FAMS, rs.permutation(FAMS)))
            null.append(accuracy(sub, a, zero_rule)[0] / n)
        null = np.array(null)
        n_extreme = int((null >= ok / n).sum())
        rows.append(dict(
            min_detections=thr, all_zero_rule=zero_rule,
            samples_retained=n, families=len({f for _, f, _ in sub}),
            top1_correct=ok, top1_pct=round(100 * ok / n, 1),
            permuted_top1_pct=round(100 * float(np.median(null)), 1),
            permuted_upper_pct=round(100 * float(np.percentile(null, 97.5)), 1),
            B=int(len(null)), n_null_at_least_as_extreme=n_extreme,
            p_empirical=round(float((1 + n_extreme) / (len(null) + 1)), 5),
            p_floor=round(float(1.0 / (len(null) + 1)), 5), seed=SEED))
        print("  thr>=%-3d %-8s %3d samples -> %3d/%3d = %.1f%% | null %.1f%% | P = %.5f"
              % (thr, zero_rule, n, ok, n, rows[-1]["top1_pct"],
                 rows[-1]["permuted_top1_pct"], rows[-1]["p_empirical"]), flush=True)

T = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
T.to_csv(os.path.join(ROOT, "tables/tableS9_inclusion_floor.csv"), index=False)
print("\nwrote tables/tableS9_inclusion_floor.csv", flush=True)
