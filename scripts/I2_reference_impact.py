"""Does adding viruses the catalogue does not contain change the family result?

Reviewer 1.2 asks whether catalogue-only detection misses viruses shared within families.
A count of additional vOTUs does not answer that: the question is whether the two reported
quantities move. So each reference is evaluated end to end under identical rules —

    UHGV            the catalogue alone, as submitted
    UHGV + 64       catalogue plus the novel vOTUs assembled from the 64 planned discovery
                    runs, one mother and one child per family (the primary sensitivity test)
    UHGV + 102      catalogue plus the novel vOTUs from the broader 102-run discovery set
                    (supplementary; that set is not family-balanced)

and the two reported quantities recomputed: strict top-one maternal matching over the same
125 child runs and 32 candidate mothers, and own-mother sharing excess.

Three things are held fixed so that only the reference differs. The candidate panel is the
same 32 mothers with the same run accessions pooled for matching. Sharing uses the same
single deepest-coverage maternal run. And every contrast is computed on the children
evaluable under BOTH references being compared, so a change in eligibility cannot be read
as a change in performance — the error the submitted read-processing table made.

Detection is the published rule in every condition, covered fraction >= 0.50, applied to the
catalogue pass and the novel pass alike, so the two tables concatenate without a scale
mismatch. A run that failed to profile is held apart from one that profiled and detected
nothing: the first is a technical failure, the second a measurement whose matching outcome
is a failure and whose sharing fraction is undefined.

Two input modes.

    From the deposited package (no cluster access needed):

        python3 I2_reference_impact.py --from-csv <package_dir> [B]

    reads data/sample_by_votu_detections.csv.gz for the catalogue pass,
    data/detections_novel_disc64.csv.gz and data/detections_novel_all102.csv.gz for the two
    expanded references, data/manifest_mother_child_matching.csv for eligibility, and
    data/run_accessions.csv plus tables/tableS13_profile_status.csv for run status. The
    detection CSVs already have the 50% breadth rule applied, so no re-thresholding occurs.

    From the raw coverage profiles:

        python3 I2_reference_impact.py <p8_work> <p22_work> <manifest.csv> [B]

Both modes write tableS11_reference_impact.csv, tableS12_novel_spread.csv and
reference_impact_meta.json to the current directory.
"""
import sys, os, json, glob
import numpy as np, pandas as pd

SEED = 20261120
MIN_READS, BREADTH, MIN_VIRUSES = 3_000_000, 0.50, 5
FROM_CSV = sys.argv[1] == "--from-csv"

if FROM_CSV:
    PKG = sys.argv[2].rstrip("/")
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    MANIFEST = os.path.join(PKG, "data", "manifest_mother_child_matching.csv")
else:
    W8, W22, MANIFEST = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000


def load_dir(d, prefix):
    """run -> set of detected features, prefixed so novel ids cannot collide with UHGV ids."""
    det, profiled = {}, set()
    for p in sorted(glob.glob(os.path.join(d, "*.gz"))):
        run = os.path.basename(p).split(".")[0]
        try:
            t = pd.read_csv(p, sep="\t")
        except Exception:
            continue
        profiled.add(run)
        cf = [c for c in t.columns if "covered fraction" in c.lower()]
        det[run] = (set(prefix + t.loc[t[cf[0]] >= BREADTH, t.columns[0]].astype(str))
                    if cf else set())
    return det, profiled


def load_csv(path, prefix, profiled_runs):
    """Same return shape as load_dir, from a deposited (run, votu) detection table.

    A run that profiled but detected nothing has no rows here, so it would be
    indistinguishable from a run that never profiled. `profiled_runs` supplies that
    distinction from the deposited status records: every profiled run gets an entry, empty
    if it detected nothing, and a run absent from the status records gets no entry at all.
    """
    t = pd.read_csv(path)
    det = {r: set() for r in profiled_runs}
    for r, g in t.groupby("run_accession"):
        det[r] = set(prefix + g.votu.astype(str))
    return det, set(det)


if FROM_CSV:
    # baseline: run_accessions.csv is the record of every run the catalogue pass profiled,
    # including the 31 that profiled with zero detections.
    acc = pd.read_csv(os.path.join(PKG, "data", "run_accessions.csv"))
    CAT, cat_prof = load_csv(os.path.join(PKG, "data", "sample_by_votu_detections.csv.gz"),
                             "", set(acc.run_accession))
    # the novel references were quantified over the paired panel recorded in the status table
    panel = set(pd.read_csv(os.path.join(PKG, "tables", "tableS13_profile_status.csv")).run)
    NOV = {tag: load_csv(os.path.join(PKG, "data", "detections_novel_%s.csv.gz" % tag),
                         "nov_%s|" % tag, panel) for tag in ["disc64", "all102"]}
else:
    CAT, cat_prof = load_dir(os.path.join(W8, "prof"), "")
    NOV = {}
    for tag in ["disc64", "all102"]:
        NOV[tag] = load_dir(os.path.join(W22, "novprof_" + tag), "nov_%s|" % tag)

M = pd.read_csv(MANIFEST)
M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
Md = M[M.read_count >= MIN_READS]
FAMS = sorted(set(Md[Md.role == "Mother"].family) & set(Md[Md.role == "Child"].family))
MOM_RUNS = {f: sorted(Md[(Md.role == "Mother") & (Md.family == f)].run_accession) for f in FAMS}
MOM_ONE = {f: Md[(Md.role == "Mother") & (Md.family == f)]
                .sort_values("read_count", ascending=False).run_accession.iloc[0] for f in FAMS}
CHILD = sorted(Md[(Md.role == "Child") & Md.family.isin(FAMS)].run_accession)
FAM_OF = dict(zip(Md.run_accession, Md.family))

CONDS = {"UHGV": None, "UHGV+64": "disc64", "UHGV+102": "all102"}
DET, NOVEL_ADDED = {}, {}
for name, tag in CONDS.items():
    d = {}
    for r in set(CAT) | (set(NOV[tag][0]) if tag else set()):
        d[r] = CAT.get(r, set()) | (NOV[tag][0].get(r, set()) if tag else set())
    DET[name] = d
    if tag:
        NOVEL_ADDED[name] = {r: len(NOV[tag][0].get(r, set())) for r in d}
    needed = set(CHILD) | {x for f in FAMS for x in MOM_RUNS[f]}
    miss = sorted(x for x in needed if x not in d)
    print("%-9s runs with detections %3d | missing from this reference %d %s"
          % (name, len(d), len(miss), miss[:4]), flush=True)


def eligible(name):
    d = DET[name]
    return {r for r in CHILD if r in d and len(d[r]) >= MIN_VIRUSES}


def hits(name, runs):
    d = DET[name]
    pool = {f: set().union(*[d.get(r, set()) for r in MOM_RUNS[f]]) for f in FAMS}
    out = {}
    for r in runs:
        k, fam = d[r], FAM_OF[r]
        sc = {f: (len(k & s) / len(k | s) if (k | s) else 0.0) for f, s in pool.items()}
        out[r] = bool(all(v < sc[fam] for f, v in sc.items() if f != fam))
    return out


def excess(name, runs):
    d = DET[name]
    one = {f: d.get(MOM_ONE[f], set()) for f in FAMS}
    per = {}
    for r in runs:
        k, fam = d[r], FAM_OF[r]
        if not k:
            continue                       # sharing fraction undefined, not zero
        own = len(k & one[fam]) / len(k)
        oth = np.mean([len(k & one[f]) / len(k) for f in FAMS if f != fam])
        per.setdefault(fam, []).append(own - oth)
    return {f: float(np.median(v)) for f, v in per.items() if v}


rng = np.random.default_rng(SEED)
rows = []
for alt in ["UHGV+64", "UHGV+102"]:
    inter = sorted(eligible("UHGV") & eligible(alt))
    ha, hb = hits("UHGV", inter), hits(alt, inter)
    xa, xb = excess("UHGV", inter), excess(alt, inter)
    common = sorted(set(xa) & set(xb))
    ma, mb = float(np.median([xa[f] for f in common])), float(np.median([xb[f] for f in common]))
    by_fam = {}
    for r in inter:
        by_fam.setdefault(FAM_OF[r], []).append(r)
    fams = sorted(by_fam)
    dt, de = [], []
    for _ in range(B):
        pick = rng.choice(len(fams), size=len(fams), replace=True)
        rr = [r for i in pick for r in by_fam[fams[i]]]
        dt.append(np.mean([hb[r] for r in rr]) - np.mean([ha[r] for r in rr]))
        fa = [xa[fams[i]] for i in pick if fams[i] in xa]
        fb = [xb[fams[i]] for i in pick if fams[i] in xb]
        de.append((np.median(fb) if fb else np.nan) - (np.median(fa) if fa else np.nan))
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    (tlo, thi), (elo, ehi) = q(dt), q(de)
    na, nb = sum(ha.values()), sum(hb.values())
    add = [NOVEL_ADDED[alt][r] for r in inter]
    rows.append(dict(
        contrast="%s vs UHGV" % alt, paired_n_child_runs=len(inter), n_families=len(common),
        only_eligible_uhgv=len(eligible("UHGV") - eligible(alt)),
        only_eligible_alternative=len(eligible(alt) - eligible("UHGV")),
        top1_correct_uhgv=na, top1_correct_alternative=nb,
        top1_pct_uhgv=100 * na / len(inter), top1_pct_alternative=100 * nb / len(inter),
        top1_change_pp=100 * (nb - na) / len(inter), top1_ci_lo_pp=100 * tlo, top1_ci_hi_pp=100 * thi,
        switched_to_correct=sum(1 for r in inter if hb[r] and not ha[r]),
        switched_to_incorrect=sum(1 for r in inter if ha[r] and not hb[r]),
        excess_uhgv=ma, excess_alternative=mb, excess_change=mb - ma,
        excess_ci_lo=elo, excess_ci_hi=ehi,
        median_detected_uhgv=float(np.median([len(DET["UHGV"][r]) for r in inter])),
        median_detected_alternative=float(np.median([len(DET[alt][r]) for r in inter])),
        median_novel_added_per_child=float(np.median(add)),
        max_novel_added_per_child=int(np.max(add)), B=B, seed=SEED))
    print("%-18s paired n=%d | top1 %d -> %d (%+.1f pp, 95%% %.1f to %.1f) | excess %+.4f -> %+.4f (%+.4f, 95%% %.4f to %.4f) | novel added per child median %.0f"
          % (rows[-1]["contrast"], len(inter), na, nb, rows[-1]["top1_change_pp"], 100 * tlo, 100 * thi,
             ma, mb, mb - ma, elo, ehi, np.median(add)), flush=True)

pd.DataFrame(rows).to_csv("tableS11_reference_impact.csv", index=False)

# how far the novel viruses spread: detected in how many families, and shared within them
spread = []
for alt, tag in [("UHGV+64", "disc64"), ("UHGV+102", "all102")]:
    nd = NOV[tag][0]
    seen = {}
    for r, s in nd.items():
        f = FAM_OF.get(r)
        if f is None:
            continue
        for v in s:
            seen.setdefault(v, set()).add(f)
    nfam = pd.Series({v: len(fs) for v, fs in seen.items()})
    # entries present in the reference but detected in no run are invisible to the
    # deposited detection tables, so this count is only available in cluster mode,
    # where the reference's own id list can be read.
    if FROM_CSV:
        n_ref = np.nan
    else:
        idlist = os.path.join(W22, "call_%s" % tag, "novel.txt")
        n_ref = (sum(1 for _ in open(idlist)) if os.path.exists(idlist) else np.nan)
    spread.append(dict(reference=alt, novel_in_reference=n_ref,
                       novel_detected_in_cohort=int(len(nfam)),
                       detected_in_one_family_only=int((nfam == 1).sum()),
                       median_families_per_novel=float(nfam.median()) if len(nfam) else np.nan,
                       max_families_per_novel=int(nfam.max()) if len(nfam) else 0))
pd.DataFrame(spread).to_csv("tableS12_novel_spread.csv", index=False)
json.dump(dict(min_reads=MIN_READS, breadth=BREADTH, min_viruses=MIN_VIRUSES, B=B, seed=SEED,
               families=len(FAMS), child_runs=len(CHILD)),
          open("reference_impact_meta.json", "w"), indent=1)
print("\nwrote tableS11_reference_impact.csv tableS12_novel_spread.csv reference_impact_meta.json")
