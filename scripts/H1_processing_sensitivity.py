"""Read-processing sensitivity: does the result survive trimming and a stricter alignment?

Reviewer 1 asked for adapter and quality trimming and for an alignment-identity threshold. The
submitted analysis applied neither. Rather than argue that the omission is harmless -- an argument
we have withdrawn, because applying a criterion identically to both arms does not make the
resulting error identical -- the cohort was re-quantified from raw reads under three additional
processing conditions and the two headline results recomputed under each.

Conditions (all other steps identical to the primary pipeline):

    primary   as submitted: no trimming, bowtie2 end-to-end defaults, no MAPQ filter
    qc        fastp adapter and quality trimming before mapping
    strict    bowtie2 with a tightened minimum alignment score
    mapq      primary alignment retained only at MAPQ >= 10, which drops reads that map
              equally well to more than one catalogue representative

Detection rule is the published one in every condition: a virus is detected in a run when its
covered fraction reaches 0.50, and the run must carry at least three million reads.

Two results are recomputed per condition:

  A. Closed-set matching. 32 mothers, each represented by the union over her timepoints; child
     samples with at least five detected viruses; Jaccard overlap; ties counted against the true
     mother. Reported as top-one accuracy with its family-label permutation null.

  B. Own-mother sharing excess. The family-level statistic on the declared 32-mother panel: per
     family, the median over that family's child samples of (fraction of the child's set shared
     with her own mother) minus (mean of the same fraction against unrelated mothers), then the
     median over families. Mothers are represented by the single deepest-coverage run here, as in
     the published analysis.

What this can and cannot settle: agreement across conditions shows the reported values do not
depend on the particular processing choices tested. It does not establish that no mapping
artefact remains, and the direction of any residual bias is still unmeasured.

Usage:  python3 H1_processing_sensitivity.py <work_dir> <cohort_metadata.tsv> [B]
        work_dir holds prof/ prof_qc/ prof_strict/ prof_mapq/
"""
import sys, os, glob, json
import numpy as np
import pandas as pd

WORK = sys.argv[1]
META = sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
MIN_READS, BREADTH, MIN_VIRUSES = 3_000_000, 0.50, 5
SEED = 20261117

CONDITIONS = [("primary", "prof"), ("qc", "prof_qc"), ("strict", "prof_strict"), ("mapq", "prof_mapq")]


def load_detections(prof_dir):
    """run_accession -> set of detected vOTUs, using the published breadth rule."""
    det = {}
    for f in sorted(glob.glob(os.path.join(prof_dir, "*.virus.tsv.gz"))):
        run = os.path.basename(f).split(".")[0]
        try:
            d = pd.read_csv(f, sep="\t")
        except Exception:
            continue
        cf = [c for c in d.columns if "covered fraction" in c.lower()]
        if cf:
            det[run] = set(d.loc[d[cf[0]] >= BREADTH, d.columns[0]].astype(str))
    return det


def cohort(meta_path):
    M = pd.read_csv(meta_path, sep="\t")
    ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
    M["family"], M["role"] = ex[0], ex[1]
    M = M.dropna(subset=["family", "role"])
    M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
    return M[M.read_count >= MIN_READS]


def matching(det, M, rs):
    """Top-one accuracy on pooled maternal sets, with a family-label permutation null."""
    M = M[M.run_accession.isin(det)]
    mom, kid = M[M.role == "Mother"], M[M.role == "Child"]
    fams = sorted(set(mom.family) & set(kid.family))
    pool = {f: set().union(*[det[r] for r in mom.loc[mom.family == f, "run_accession"]])
            for f in fams}
    elig = [(r.run_accession, r.family) for _, r in kid.iterrows()
            if r.family in pool and len(det.get(r.run_accession, ())) >= MIN_VIRUSES]

    def top1(assign):
        ok = 0
        for run, fam in elig:
            k = det[run]
            true = assign[fam]
            sc = {f: (len(k & s) / len(k | s) if (k | s) else 0.0) for f, s in pool.items()}
            own = sc[true]
            if all(v < own for f, v in sc.items() if f != true):
                ok += 1
        return ok / len(elig)

    obs = top1({f: f for f in fams})
    null = []
    for _ in range(B):
        perm = rs.permutation(fams)
        null.append(top1({f: perm[i] for i, f in enumerate(fams)}))
    null = np.array(null)
    n_ext = int((null >= obs).sum())
    return dict(n_families=len(fams), n_child_samples=len(elig), top1=float(obs),
                null_median=float(np.median(null)), null_upper=float(np.percentile(null, 97.5)),
                B=B, n_null_at_least_as_extreme=n_ext, p_empirical=float((n_ext + 1) / (B + 1)),
                p_floor=float(1 / (B + 1)))


def sharing_excess(det, M, rs):
    """Family-level own-mother excess, mothers represented by their single deepest run.

    Definition follows the published statistic exactly: per child sample, the fraction of
    that child's detected set shared with her own mother minus the MEAN of the same
    fraction against every unrelated mother; median within family, then across families.
    """
    M = M[M.run_accession.isin(det)]
    mom, kid = M[M.role == "Mother"], M[M.role == "Child"]
    fams = sorted(set(mom.family) & set(kid.family))
    one = {f: det[g.sort_values("read_count", ascending=False).run_accession.iloc[0]]
           for f, g in mom.groupby("family") if f in fams}
    kids = [(r.run_accession, r.family) for _, r in kid.iterrows()
            if r.family in one and len(det.get(r.run_accession, ())) >= MIN_VIRUSES]

    def excess(assign):
        per_fam = {}
        for run, fam in kids:
            k = det[run]
            true = assign[fam]
            own = len(k & one[true]) / len(k)
            unrel = float(np.mean([len(k & s) / len(k) for f, s in one.items() if f != true]))
            per_fam.setdefault(fam, []).append(own - unrel)
        vals = [float(np.median(v)) for v in per_fam.values()]
        return float(np.median(vals)), len(vals), sum(1 for v in vals if v > 0)

    obs, n_fam, n_pos = excess({f: f for f in one})
    null = []
    for _ in range(B):
        perm = rs.permutation(sorted(one))
        null.append(excess({f: perm[i] for i, f in enumerate(sorted(one))})[0])
    null = np.array(null)
    n_ext = int((null >= obs).sum())
    return dict(n_families=n_fam, n_positive=n_pos, n_child_samples=len(kids),
                excess=float(obs), null_median=float(np.median(null)),
                B=B, n_null_at_least_as_extreme=n_ext,
                p_empirical=float((n_ext + 1) / (B + 1)), p_floor=float(1 / (B + 1)))


M = cohort(META)
out, rows = {}, []
for name, sub in CONDITIONS:
    d = os.path.join(WORK, sub)
    if not os.path.isdir(d):
        print("  %-8s MISSING %s" % (name, d), flush=True)
        continue
    det = load_detections(d)
    if not det:
        print("  %-8s no profiles in %s" % (name, d), flush=True)
        continue
    rs = np.random.RandomState(SEED)
    mt = matching(det, M, rs)
    rs = np.random.RandomState(SEED)
    sh = sharing_excess(det, M, rs)
    med_rich = float(np.median([len(v) for v in det.values()]))
    out[name] = dict(n_runs_profiled=len(det), median_detected_per_run=med_rich,
                     matching=mt, sharing=sh, seed=SEED)
    rows.append(dict(condition=name, runs_profiled=len(det), median_detected_per_run=med_rich,
                     child_samples=mt["n_child_samples"], top1_pct=round(100 * mt["top1"], 1),
                     top1_null_pct=round(100 * mt["null_median"], 1),
                     top1_p=mt["p_empirical"], families=sh["n_families"],
                     sharing_excess=round(sh["excess"], 4),
                     sharing_null=round(sh["null_median"], 4),
                     sharing_positive=sh["n_positive"], sharing_p=sh["p_empirical"]))
    print("  %-8s runs %3d | median detected %5.0f | top-1 %.1f%% (null %.1f%%, P=%.4f) | "
          "excess %+.4f (null %+.4f, %d/%d positive, P=%.4f)"
          % (name, len(det), med_rich, 100 * mt["top1"], 100 * mt["null_median"],
             mt["p_empirical"], sh["excess"], sh["null_median"], sh["n_positive"],
             sh["n_families"], sh["p_empirical"]), flush=True)

T = pd.DataFrame(rows)
T.to_csv("processing_sensitivity.csv", index=False)
json.dump(out, open("processing_sensitivity.json", "w"), indent=1)
if "primary" in out and len(out) > 1:
    base = out["primary"]
    print("\n=== deviation from the primary pipeline ===", flush=True)
    for name in out:
        if name == "primary":
            continue
        print("  %-8s top-1 %+.1f points | excess %+.4f"
              % (name, 100 * (out[name]["matching"]["top1"] - base["matching"]["top1"]),
                 out[name]["sharing"]["excess"] - base["sharing"]["excess"]), flush=True)
print("\nwrote processing_sensitivity.csv processing_sensitivity.json", flush=True)
