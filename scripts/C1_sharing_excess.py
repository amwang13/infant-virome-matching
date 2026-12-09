"""Own-mother sharing excess: observed statistic, permutation null, and rarefaction,
all on one explicitly defined maternal panel.

The primary panel is the 32 families in which BOTH a mother and a child have a
depth-passing run -- the same panel the identification analysis ranks against. A child's
unrelated arm is therefore averaged over the other 31 mothers of that panel. The wider
panel of every mother with a depth-passing run, including those whose children were not
quantified, is generated here too but written to a separately labelled block; it is a
sensitivity analysis, not the reported design.

Each mother is represented by her single deepest-coverage run, not by the union over her
timepoints. That differs from the pooled sets used for ranking and is why the smallest
maternal set here is smaller than the smallest pooled set; both minima are recorded.

Three summaries of the same comparison are reported and must not be confused:
  family-level (reported)  median over families of the within-family median of
                           (own - mean unrelated), one value per family
  sample-level             median over child samples of (own - mean unrelated), which
                           weights families by how often they were sampled
  rarefied family-level    the family-level statistic after every maternal set is
                           subsampled WITHOUT replacement to the smallest set size, so
                           every mother contributes an equal number of viruses

The permutation relabels which mother is the target family and recomputes the whole
statistic inside each draw. Rarefaction draws are a dispersion over subsampling, not a
confidence interval over families, and are reported as such.

Inputs  : data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv
Outputs : source_data/_all/sharing_excess.json, source_data/_all/sharing_per_family.csv
Usage   : python3 C1_sharing_excess.py [package_root] [B] [rarefaction_draws]
"""
import sys, os, json
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
R_DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
SEED = 20260812
MIN_CHILD_DETECTIONS = 5

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
det = {r: set(g.votu) for r, g in D.groupby("run_accession")}

mother_runs = MM[(MM.role == "Mother") & MM.depth_pass]
child_runs = MM[(MM.role == "Child") & MM.depth_pass]
PAIRED = sorted(set(mother_runs.family) & set(child_runs.family))   # the 32-family panel
ALL_MOTHERS = sorted(mother_runs.family.unique())                    # the wider panel


def deepest(families):
    """One representative maternal set per family: her single deepest-coverage run."""
    out = {}
    for f in families:
        g = mother_runs[mother_runs.family == f]
        g = g[g.run_accession.isin(det)]
        if not len(g):
            continue
        run = g.sort_values("read_count", ascending=False).run_accession.iloc[0]
        out[f] = det[run]
    return out


def pooled(families):
    """Union over a family's maternal timepoints, as used for ranking."""
    return {f: set().union(*[det[r] for r in mother_runs.loc[mother_runs.family == f,
                                                             "run_accession"] if r in det])
            for f in families}


def excess(panel, assign, src=None):
    """Per-child-sample own-minus-mean-unrelated, then median within and across families.

    `assign` maps a family to the mother family treated as its own; the identity map gives
    the observed statistic and a permutation of it gives a null draw. The unrelated arm is
    every other mother of `panel`, so the panel fixes the denominator in both arms.
    """
    src = src if src is not None else panel
    per_sample, by_family = [], {}
    for _, r in child_runs.iterrows():
        k = det.get(r.run_accession)
        if k is None or len(k) < MIN_CHILD_DETECTIONS or r.family not in assign:
            continue
        tgt = assign[r.family]
        if tgt not in src:
            continue
        own = len(k & src[tgt]) / len(k)
        unrel = [len(k & src[f]) / len(k) for f in src if f != tgt]
        if not unrel:
            continue
        v = own - float(np.mean(unrel))
        per_sample.append(v)
        by_family.setdefault(r.family, []).append(v)
    fam = {f: float(np.median(v)) for f, v in by_family.items()}
    family_level = float(np.median(list(fam.values()))) if fam else float("nan")
    sample_level = float(np.median(per_sample)) if per_sample else float("nan")
    return family_level, sample_level, fam, len(per_sample)


def run(panel_families, label):
    panel = deepest(panel_families)
    ident = {f: f for f in panel}
    obs, obs_sample, per_family, n_samples = excess(panel, ident)

    rs = np.random.RandomState(SEED)
    fams = sorted(panel)
    null = []
    for _ in range(B):
        v, _, _, _ = excess(panel, dict(zip(fams, rs.permutation(fams))))
        if v == v:
            null.append(v)
    null = np.array(null)
    n_extreme = int((null >= obs).sum())
    p = float((1 + n_extreme) / (len(null) + 1))

    nmin = min(len(s) for s in panel.values())
    rar = []
    for _ in range(R_DRAWS):
        sub = {f: set(rs.choice(sorted(s), size=nmin, replace=False)) for f, s in panel.items()}
        v, _, _, _ = excess(panel, ident, src=sub)
        rar.append(v)
    rar = np.array(rar)

    pool = pooled(panel_families)
    out = dict(
        panel=label, n_candidate_mothers=len(panel), n_families_scored=len(per_family),
        n_child_samples=n_samples, n_families_positive=int(sum(1 for v in per_family.values() if v > 0)),
        statistic="median over families of the within-family median of (own - mean unrelated)",
        direction="greater", observed_family_level=obs, observed_sample_level=obs_sample,
        null_median=float(np.median(null)), null_lo=float(np.percentile(null, 2.5)),
        null_hi=float(np.percentile(null, 97.5)),
        n_valid_null_draws=int(len(null)), n_null_at_least_as_extreme=n_extreme,
        p_empirical=p, p_floor=float(1.0 / (len(null) + 1)),
        rarefy_target=int(nmin), rarefy_draws=int(R_DRAWS),
        rarefied_family_level=float(np.median(rar)),
        rarefied_spread_lo=float(np.percentile(rar, 2.5)),
        rarefied_spread_hi=float(np.percentile(rar, 97.5)),
        rarefied_interval_meaning="2.5-97.5th percentile over subsampling draws, not a confidence interval over families",
        min_single_run_set=int(nmin), min_pooled_set=int(min(len(s) for s in pool.values())),
        seed=SEED)
    return out, per_family


primary, per_family = run(PAIRED, "32 paired mothers (reported)")
sensitivity, _ = run(ALL_MOTHERS, "43 mothers with a depth-passing run (sensitivity)")

os.makedirs(os.path.join(ROOT, "source_data/_all"), exist_ok=True)
json.dump(dict(primary=primary, sensitivity=sensitivity),
          open(os.path.join(ROOT, "source_data/_all/sharing_excess.json"), "w"), indent=1)
pd.DataFrame(sorted(per_family.items()), columns=["family", "excess"]).to_csv(
    os.path.join(ROOT, "source_data/_all/sharing_per_family.csv"), index=False)

for r in (primary, sensitivity):
    print("[%s]" % r["panel"], flush=True)
    print("  family-level %+.5f | sample-level %+.5f | %d families (%d positive), %d child samples"
          % (r["observed_family_level"], r["observed_sample_level"], r["n_families_scored"],
             r["n_families_positive"], r["n_child_samples"]), flush=True)
    print("  null %+.5f [%+.5f, %+.5f] | %d of %d draws >= observed | P = %.5f (floor %.5f)"
          % (r["null_median"], r["null_lo"], r["null_hi"], r["n_null_at_least_as_extreme"],
             r["n_valid_null_draws"], r["p_empirical"], r["p_floor"]), flush=True)
    print("  rarefied to %d viruses per mother over %d draws: %+.5f [%+.5f, %+.5f]"
          % (r["rarefy_target"], r["rarefy_draws"], r["rarefied_family_level"],
             r["rarefied_spread_lo"], r["rarefied_spread_hi"]), flush=True)
    print("  smallest single-run maternal set %d | smallest pooled set %d\n"
          % (r["min_single_run_set"], r["min_pooled_set"]), flush=True)
