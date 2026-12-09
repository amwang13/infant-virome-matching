"""One table for every sensitivity analysis of the closed-set matching result.

Each row reports the two quantities separately, because they answer different questions and
do not have to move together: matching accuracy (can a child sample be assigned to its own
mother among the 32 candidates) and the own-mother sharing excess (how much more of a child
is found in its own mother than in an unrelated one). A design change can shrink the second
while leaving the first intact.

The independent unit is the family, not the child sample: the 125 child samples come from
32 families, so a confidence interval that resamples samples would treat repeated sampling
of one infant as independent evidence. Every interval here resamples the 32 families with
replacement and carries each sampled family's child runs with it, matching the scheme
already used for tableS11 and tableS13. Accuracy is reported both as the sample-level
percentage and as the family-weighted mean (each family contributing once), and the
permutation nulls relabel mothers at the family level.

Rows whose confidence interval is computed here: single maternal timepoint, maternal
rarefaction, and the coverage-breadth thresholds. Rows for reference expansion and read
processing are carried over from tableS11 and tableS13, which already bootstrap families.

For the two designs that involve a random choice (which maternal timepoint to keep; which
vOTUs survive rarefaction) the point estimate is the median over REALISATIONS independent
draws, and each bootstrap replicate draws a fresh realisation, so the interval carries both
the family sampling and the draw.

Inputs  : data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv,
          tables/tableS11_reference_impact.csv, tables/tableS13_paired.csv
Outputs : tables/tableS14_robustness_summary.csv
Usage   : python3 p19_robustness_summary.py [package_root] [B] [REALISATIONS]
"""
import sys, os
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
REALISATIONS = int(sys.argv[3]) if len(sys.argv) > 3 else 25
SEED = 20261123
MIN_CHILD_DETECTIONS = 5
BASE_BREADTH = 0.50
BREADTHS = [0.60, 0.70, 0.75, 0.80, 0.90]

D = pd.read_csv(os.path.join(ROOT, "data/sample_by_votu_detections.csv.gz"))
MM = pd.read_csv(os.path.join(ROOT, "data/manifest_mother_child_matching.csv"))
D = D[D.run_accession.isin(set(MM[MM.depth_pass].run_accession))]
MR = MM[(MM.role == "Mother") & MM.depth_pass]
CR = MM[(MM.role == "Child") & MM.depth_pass]
PAIRED = sorted(set(MR.family) & set(CR.family))
ROLE = dict(zip(MM.run_accession, MM.role))
FAM_OF = dict(zip(MM.run_accession, MM.family))
MOM_RUNS = {f: list(MR.loc[MR.family == f].sort_values("read_count", ascending=False)
                    .run_accession) for f in PAIRED}


def detections(breadth):
    d = D[D.covered_fraction >= breadth]
    return {r: set(g.votu) for r, g in d.groupby("run_accession")}


def child_sets(det):
    return {r: s for r, s in det.items()
            if ROLE.get(r) == "Child" and FAM_OF.get(r) in PAIRED
            and len(s) >= MIN_CHILD_DETECTIONS}


def correctness(kids, mothers):
    """Conservative top-one: a tie with any other mother counts as a failure."""
    kr, fs = sorted(kids), sorted(mothers)
    vocab = sorted(set().union(*kids.values()) | set().union(*mothers.values()))
    idx = {v: i for i, v in enumerate(vocab)}
    K = np.zeros((len(kr), len(idx)), np.float32)
    Mx = np.zeros((len(fs), len(idx)), np.float32)
    for i, r in enumerate(kr):
        K[i, [idx[v] for v in kids[r]]] = 1
    for j, f in enumerate(fs):
        Mx[j, [idx[v] for v in mothers[f]]] = 1
    inter = K @ Mx.T
    uni = K.sum(1)[:, None] + Mx.sum(1)[None, :] - inter
    sc = np.divide(inter, uni, out=np.zeros_like(inter), where=uni > 0)
    own_j = np.array([fs.index(FAM_OF[r]) for r in kr])
    own = sc[np.arange(len(kr)), own_j]
    other = sc.copy()
    other[np.arange(len(kr)), own_j] = -1.0
    return dict(zip(kr, (own > other.max(1)).astype(int)))


def family_excess(kids, representative):
    """Own minus mean unrelated fraction of the child's set, median within each family."""
    per = {}
    for r, k in kids.items():
        f = FAM_OF[r]
        if not k or f not in representative:
            continue
        own = len(k & representative[f]) / len(k)
        oth = np.mean([len(k & representative[g]) / len(k) for g in representative if g != f])
        per.setdefault(f, []).append(own - oth)
    return {f: float(np.median(v)) for f, v in per.items() if v}


DET0 = detections(BASE_BREADTH)
KIDS0 = child_sets(DET0)
MOTHERS0 = {f: set().union(*[DET0.get(r, set()) for r in MOM_RUNS[f]]) for f in PAIRED}
ONE0 = {f: DET0.get(MOM_RUNS[f][0], set()) for f in PAIRED}
HIT0 = correctness(KIDS0, MOTHERS0)
EXC0 = family_excess(KIDS0, ONE0)
UNION_MIN = min(len(s) for s in MOTHERS0.values())


def variant_single_timepoint(rng):
    m = {f: DET0.get(rs[rng.integers(len(rs))], set()) for f, rs in MOM_RUNS.items()}
    return m, m


def variant_rarefied(rng, target=None):
    t = target or UNION_MIN
    m = {}
    for f, s in MOTHERS0.items():
        v = sorted(s)
        m[f] = set(np.array(v)[rng.choice(len(v), size=min(t, len(v)), replace=False)]) \
            if len(v) > t else set(v)
    return m, m


def variant_breadth(breadth):
    det = detections(breadth)
    kids = child_sets(det)
    mothers = {f: set().union(*[det.get(r, set()) for r in MOM_RUNS[f]]) for f in PAIRED}
    one = {f: det.get(MOM_RUNS[f][0], set()) for f in PAIRED}
    return kids, mothers, one


def summarise(label, kids_v, hit_v, exc_v, boot_hits, boot_excs, rng, note=""):
    """Paired contrast against the baseline on the samples evaluable in both arms."""
    inter = sorted(set(KIDS0) & set(kids_v))
    by_fam = {}
    for r in inter:
        by_fam.setdefault(FAM_OF[r], []).append(r)
    fams = sorted(by_fam)
    a = np.array([HIT0[r] for r in inter])
    b = np.array([hit_v[r] for r in inter])
    common = sorted(set(EXC0) & set(exc_v))
    ea = float(np.median([EXC0[f] for f in common]))
    eb = float(np.median([exc_v[f] for f in common]))
    dt, de = [], []
    for k in range(B):
        pick = rng.choice(len(fams), size=len(fams), replace=True)
        rr = [r for i in pick for r in by_fam[fams[i]]]
        hb = boot_hits(k, rng) if boot_hits is not None else hit_v
        xb = boot_excs(k, rng) if boot_excs is not None else exc_v
        rr = [r for r in rr if r in hb]
        if not rr:
            continue
        dt.append(np.mean([hb[r] for r in rr]) - np.mean([HIT0[r] for r in rr]))
        fb = [xb[fams[i]] for i in pick if fams[i] in xb]
        fa = [EXC0[fams[i]] for i in pick if fams[i] in EXC0]
        de.append((np.median(fb) if fb else np.nan) - (np.median(fa) if fa else np.nan))
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    tlo, thi = q(dt)
    elo, ehi = q(de)
    fw_a = float(pd.Series(a, index=[FAM_OF[r] for r in inter]).groupby(level=0).mean().mean())
    fw_b = float(pd.Series(b, index=[FAM_OF[r] for r in inter]).groupby(level=0).mean().mean())
    return dict(
        analysis=label, n_child_samples=len(inter), n_families=len(fams),
        top1_baseline_pct=round(100 * a.mean(), 1), top1_variant_pct=round(100 * b.mean(), 1),
        top1_change_pp=round(100 * (b.mean() - a.mean()), 1),
        top1_ci_lo_pp=round(100 * tlo, 2), top1_ci_hi_pp=round(100 * thi, 2),
        top1_family_weighted_baseline_pct=round(100 * fw_a, 1),
        top1_family_weighted_variant_pct=round(100 * fw_b, 1),
        excess_baseline=round(ea, 4), excess_variant=round(eb, 4),
        excess_change=round(eb - ea, 4),
        excess_ci_lo=round(elo, 4), excess_ci_hi=round(ehi, 4),
        ci_unit="family", B=B, note=note)


rng = np.random.default_rng(SEED)
rows = [dict(analysis="Baseline (maternal union, UHGV, 50% breadth)",
             n_child_samples=len(KIDS0), n_families=len(set(FAM_OF[r] for r in KIDS0)),
             top1_baseline_pct=round(100 * np.mean(list(HIT0.values())), 1),
             top1_variant_pct=round(100 * np.mean(list(HIT0.values())), 1),
             top1_change_pp=0.0, top1_ci_lo_pp=np.nan, top1_ci_hi_pp=np.nan,
             top1_family_weighted_baseline_pct=round(100 * float(pd.Series(
                 list(HIT0.values()), index=[FAM_OF[r] for r in HIT0]).groupby(level=0).mean().mean()), 1),
             top1_family_weighted_variant_pct=round(100 * float(pd.Series(
                 list(HIT0.values()), index=[FAM_OF[r] for r in HIT0]).groupby(level=0).mean().mean()), 1),
             excess_baseline=round(float(np.median(list(EXC0.values()))), 4),
             excess_variant=round(float(np.median(list(EXC0.values()))), 4),
             excess_change=0.0, excess_ci_lo=np.nan, excess_ci_hi=np.nan,
             ci_unit="family", B=B, note="reference row")]

# --- stochastic designs: point estimate is the median over independent realisations -------
for label, maker, note in [
        ("Single maternal timepoint", lambda r: variant_single_timepoint(r),
         "one maternal run per family, drawn at random; %d realisations" % REALISATIONS),
        ("Maternal sets rarefied to %d vOTUs" % UNION_MIN, lambda r: variant_rarefied(r),
         "maternal union subsampled without replacement to the smallest union; "
         "%d realisations" % REALISATIONS)]:
    acc, exc = [], []
    for _ in range(REALISATIONS):
        mothers, one = maker(rng)
        h = correctness(KIDS0, mothers)
        acc.append(np.mean(list(h.values())))
        exc.append(float(np.median(list(family_excess(KIDS0, one).values()))))
    mothers, one = maker(rng)
    hit_v = correctness(KIDS0, mothers)
    exc_v = family_excess(KIDS0, one)
    cache = {}

    def boot_h(k, r, _m=maker, _c=cache):
        if k not in _c:
            mm, oo = _m(r)
            _c[k] = (correctness(KIDS0, mm), family_excess(KIDS0, oo))
        return _c[k][0]

    def boot_e(k, r, _c=cache):
        return _c[k][1]

    row = summarise(label, KIDS0, hit_v, exc_v, boot_h, boot_e, rng, note)
    row["top1_variant_pct"] = round(100 * float(np.median(acc)), 1)
    row["top1_change_pp"] = round(row["top1_variant_pct"] - row["top1_baseline_pct"], 1)
    row["excess_variant"] = round(float(np.median(exc)), 4)
    row["excess_change"] = round(row["excess_variant"] - row["excess_baseline"], 4)
    rows.append(row)
    cache.clear()
    print("  %-44s %s" % (label, "done"), flush=True)

# --- deterministic designs ---------------------------------------------------------------
for t in BREADTHS:
    kids, mothers, one = variant_breadth(t)
    rows.append(summarise("Detection threshold %d%% coverage breadth" % int(t * 100),
                          kids, correctness(kids, mothers), family_excess(kids, one),
                          None, None, rng,
                          "paired to the baseline on samples evaluable at both thresholds"))
    print("  %-44s %s" % (rows[-1]["analysis"], "done"), flush=True)

# --- rows already bootstrapped over families in their own scripts -------------------------
T11 = pd.read_csv(os.path.join(ROOT, "tables/tableS11_reference_impact.csv"))
for _, r in T11.iterrows():
    rows.append(dict(
        analysis="Reference expansion: %s" % r.contrast.split(" vs ")[0],
        n_child_samples=int(r.paired_n_child_runs), n_families=int(r.n_families),
        top1_baseline_pct=round(r.top1_pct_uhgv, 1), top1_variant_pct=round(r.top1_pct_alternative, 1),
        top1_change_pp=round(r.top1_change_pp, 1),
        top1_ci_lo_pp=round(r.top1_ci_lo_pp, 1), top1_ci_hi_pp=round(r.top1_ci_hi_pp, 1),
        top1_family_weighted_baseline_pct=np.nan, top1_family_weighted_variant_pct=np.nan,
        excess_baseline=round(r.excess_uhgv, 4), excess_variant=round(r.excess_alternative, 4),
        excess_change=round(r.excess_change, 4),
        excess_ci_lo=round(r.excess_ci_lo, 4), excess_ci_hi=round(r.excess_ci_hi, 4),
        ci_unit="family", B=int(r.B), note="from tableS11"))

T13 = pd.read_csv(os.path.join(ROOT, "tables/tableS13_paired.csv"))
NAME = {"fastp": "fastp trimming", "strict_score": "strict alignment scoring",
        "mapq10": "MAPQ >= 10"}
for _, r in T13.iterrows():
    key = r.contrast.split(" vs ")[0]
    rows.append(dict(
        analysis="Read processing: %s" % NAME.get(key, key),
        n_child_samples=int(r.paired_n_child_runs), n_families=int(r.n_families),
        top1_baseline_pct=round(r.top1_pct_baseline, 1),
        top1_variant_pct=round(r.top1_pct_alternative, 1),
        top1_change_pp=round(r.top1_change_pp, 1),
        top1_ci_lo_pp=round(r.top1_ci_lo_pp, 1), top1_ci_hi_pp=round(r.top1_ci_hi_pp, 1),
        top1_family_weighted_baseline_pct=np.nan, top1_family_weighted_variant_pct=np.nan,
        excess_baseline=round(r.excess_baseline, 4), excess_variant=round(r.excess_alternative, 4),
        excess_change=round(r.excess_change, 4),
        excess_ci_lo=round(r.excess_ci_lo, 4), excess_ci_hi=round(r.excess_ci_hi, 4),
        ci_unit="family", B=int(r.B), note="from tableS13"))

T = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
T.to_csv(os.path.join(ROOT, "tables/tableS14_robustness_summary.csv"), index=False)
print("\nwrote tables/tableS14_robustness_summary.csv | %d rows | smallest maternal union %d vOTUs"
      % (len(T), UNION_MIN))
print(T[["analysis", "n_child_samples", "n_families", "top1_variant_pct", "top1_change_pp",
         "top1_ci_lo_pp", "top1_ci_hi_pp", "excess_variant", "excess_change"]]
      .to_string(index=False))
