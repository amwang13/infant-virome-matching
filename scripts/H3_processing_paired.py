"""Paired read-processing sensitivity, with the maternal side matched as well as the child side.

This supersedes H2_processing_paired.py, which had two defects on the maternal side.

First, it globbed every `*.gz` in a profile directory. The baseline directory holds a viral
and a prokaryote table per run; the prokaryote table was read and then overwritten by the
viral one for runs that have both, but a run with only one of the two would have been read
from whichever file existed. Only `*.virus.tsv.gz` is read here.

Second, a maternal run with no profile under a condition was treated as an empty detection
set. That is not a neutral default: it changes that mother's representation as an own mother
and as an unrelated candidate, and it changes which runs enter the pooled matching profile,
so the contrast would no longer isolate the processing change. Here the maternal input is
intersected across the two conditions being compared — a maternal run missing from either
arm is dropped from both — and sharing uses the deepest maternal run available in both arms
rather than the deepest overall. The accessions actually used are written out per contrast.

Child eligibility is handled as before: each contrast is restricted to the children that
clear the five-virus floor under both conditions.

Two input modes.

    From the deposited package (no cluster access needed):

        python3 H3_processing_paired.py --from-csv <package_dir> [B]

    reads data/sample_by_votu_detections.csv.gz for the baseline and
    data/detections_fastp.csv.gz, data/detections_strict_score.csv.gz and
    data/detections_mapq10.csv.gz for the three alternatives, with
    data/manifest_mother_child_matching.csv for eligibility. Run status comes from
    data/run_accessions.csv for the baseline and tables/tableS13_profile_status.csv for the
    alternatives, which is what separates a run that profiled and detected nothing from a
    run with no profile. The detection CSVs already have the 50% breadth rule applied.

    From the raw coverage profiles:

        python3 H3_processing_paired.py <work_dir> <manifest.csv> [B]

Both modes write tableS13_paired.csv, tableS13_run_level_audit.csv,
tableS13_maternal_inputs.csv, tableS13_profile_status.csv and processing_paired_meta.json
to the current directory.
"""
import sys, os, json, glob
import numpy as np, pandas as pd

SEED = 20261120
MIN_READS, BREADTH, MIN_VIRUSES = 3_000_000, 0.50, 5
CONDITIONS = [("baseline", "prof"), ("fastp", "prof_qc"),
              ("strict_score", "prof_strict"), ("mapq10", "prof_mapq")]
PAIRS = [("baseline", "fastp"), ("baseline", "strict_score"), ("baseline", "mapq10")]
FROM_CSV = sys.argv[1] == "--from-csv"

if FROM_CSV:
    PKG = sys.argv[2].rstrip("/")
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    MANIFEST = os.path.join(PKG, "data", "manifest_mother_child_matching.csv")
    CSV_OF = {"baseline": "sample_by_votu_detections.csv.gz",
              "fastp": "detections_fastp.csv.gz",
              "strict_score": "detections_strict_score.csv.gz",
              "mapq10": "detections_mapq10.csv.gz"}
else:
    WORK, MANIFEST = sys.argv[1], sys.argv[2]
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000


def load_condition_csv(name):
    """Same return shape as load_condition, from the deposited detection tables.

    `profiled` must come from the status records rather than from the detection table,
    because a run that profiled and detected nothing contributes no rows. The baseline
    record is run_accessions.csv, which lists every profiled run with its detection count;
    the alternatives are recorded per condition in tableS13_profile_status.csv.
    """
    if name == "baseline":
        acc = pd.read_csv(os.path.join(PKG, "data", "run_accessions.csv"))
        profiled = set(acc.run_accession)
    else:
        st = pd.read_csv(os.path.join(PKG, "tables", "tableS13_profile_status.csv"))
        col = "%s_status" % name
        profiled = set(st.loc[st[col].astype(str).str.startswith("profiled"), "run"])
    det = {r: set() for r in profiled}
    t = pd.read_csv(os.path.join(PKG, "data", CSV_OF[name]))
    for r, g in t.groupby("run_accession"):
        if r in det:
            det[r] = set(g.votu.astype(str))
    empty = {r for r, s in det.items() if not s}
    return det, profiled, empty


def load_condition(prof_dir):
    """run -> detected vOTUs, from the viral table only; plus which runs profiled at all."""
    det, profiled, empty = {}, set(), set()
    for p in sorted(glob.glob(os.path.join(WORK, prof_dir, "*.virus.tsv.gz"))):
        run = os.path.basename(p).replace(".virus.tsv.gz", "")
        try:
            d = pd.read_csv(p, sep="\t")
        except Exception:
            continue
        profiled.add(run)
        cf = [c for c in d.columns if "covered fraction" in c.lower()]
        s = set(d.loc[d[cf[0]] >= BREADTH, d.columns[0]].astype(str)) if cf else set()
        det[run] = s
        if not s:
            empty.add(run)
    return det, profiled, empty


M = pd.read_csv(MANIFEST)
M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
Md = M[M.read_count >= MIN_READS]
FAMS = sorted(set(Md[Md.role == "Mother"].family) & set(Md[Md.role == "Child"].family))
MOM_ALL = {f: list(Md[(Md.role == "Mother") & (Md.family == f)]
                   .sort_values("read_count", ascending=False).run_accession) for f in FAMS}
CHILD = sorted(Md[(Md.role == "Child") & Md.family.isin(FAMS)].run_accession)
FAM_OF = dict(zip(Md.run_accession, Md.family))

COND = {}
for name, d in CONDITIONS:
    det, profiled, empty = (load_condition_csv(name) if FROM_CSV
                            else load_condition(d))
    COND[name] = dict(det=det, profiled=profiled, empty=empty)
    miss = [r for f in FAMS for r in MOM_ALL[f] if r not in profiled]
    print("%-13s viral profiles %3d | empty detections %2d | maternal runs absent %d %s"
          % (name, len(profiled), len(empty), len(miss), miss[:4]), flush=True)


def maternal_inputs(a, b):
    """Maternal runs usable in BOTH arms, and the deepest such run per family for sharing."""
    pa, pb = COND[a]["profiled"], COND[b]["profiled"]
    pool, one, dropped = {}, {}, []
    for f in FAMS:
        avail = [r for r in MOM_ALL[f] if r in pa and r in pb]
        dropped += [r for r in MOM_ALL[f] if r not in avail]
        pool[f] = avail
        if avail:
            one[f] = avail[0]            # MOM_ALL is already depth-sorted
    return pool, one, dropped


def eligible(name):
    det = COND[name]["det"]
    return {r for r in CHILD if r in det and len(det[r]) >= MIN_VIRUSES}


def hits(name, runs, pool):
    det = COND[name]["det"]
    P = {f: set().union(*[det.get(r, set()) for r in rs]) if rs else set()
         for f, rs in pool.items()}
    out = {}
    for r in runs:
        k, fam = det[r], FAM_OF[r]
        sc = {f: (len(k & s) / len(k | s) if (k | s) else 0.0) for f, s in P.items()}
        out[r] = bool(all(v < sc[fam] for f, v in sc.items() if f != fam))
    return out


def excess(name, runs, one):
    det = COND[name]["det"]
    O = {f: det.get(r, set()) for f, r in one.items()}
    per = {}
    for r in runs:
        k, fam = det[r], FAM_OF[r]
        if not k or fam not in O:
            continue                      # undefined, not zero
        own = len(k & O[fam]) / len(k)
        oth = np.mean([len(k & O[f]) / len(k) for f in O if f != fam])
        per.setdefault(fam, []).append(own - oth)
    return {f: float(np.median(v)) for f, v in per.items() if v}


rng = np.random.default_rng(SEED)
rows, audit, used = [], [], []

for a, b in PAIRS:
    pool, one, dropped = maternal_inputs(a, b)
    inter = sorted(eligible(a) & eligible(b))
    ha, hb = hits(a, inter, pool), hits(b, inter, pool)
    xa, xb = excess(a, inter, one), excess(b, inter, one)
    common = sorted(set(xa) & set(xb))
    ma = float(np.median([xa[f] for f in common])); mb = float(np.median([xb[f] for f in common]))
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
    rows.append(dict(
        contrast="%s vs %s" % (b, a), paired_n_child_runs=len(inter), n_families=len(common),
        maternal_runs_used=sum(len(v) for v in pool.values()),
        maternal_runs_dropped=len(dropped), maternal_runs_dropped_list=";".join(sorted(set(dropped))),
        families_without_maternal_input=sum(1 for f in FAMS if not pool[f]),
        only_eligible_in_baseline=len(eligible(a) - eligible(b)),
        only_eligible_in_alternative=len(eligible(b) - eligible(a)),
        top1_correct_baseline=na, top1_correct_alternative=nb,
        top1_pct_baseline=100 * na / len(inter), top1_pct_alternative=100 * nb / len(inter),
        top1_change_pp=100 * (nb - na) / len(inter), top1_ci_lo_pp=100 * tlo, top1_ci_hi_pp=100 * thi,
        switched_to_correct=sum(1 for r in inter if hb[r] and not ha[r]),
        switched_to_incorrect=sum(1 for r in inter if ha[r] and not hb[r]),
        excess_baseline=ma, excess_alternative=mb, excess_change=mb - ma,
        excess_ci_lo=elo, excess_ci_hi=ehi,
        median_detections_baseline=float(np.median([len(COND[a]["det"][r]) for r in inter])),
        median_detections_alternative=float(np.median([len(COND[b]["det"][r]) for r in inter])),
        B=B, seed=SEED))
    print("%-28s n=%d | maternal runs %d (dropped %d) | top1 %d -> %d (%+.1f pp, 95%% %.1f to %.1f) | excess %+.4f -> %+.4f (%+.4f, 95%% %.4f to %.4f)"
          % (rows[-1]["contrast"], len(inter), rows[-1]["maternal_runs_used"], len(dropped),
             na, nb, rows[-1]["top1_change_pp"], 100 * tlo, 100 * thi, ma, mb, mb - ma, elo, ehi),
          flush=True)
    for f in FAMS:
        used.append(dict(contrast=rows[-1]["contrast"], family=f,
                         pooled_maternal_runs=";".join(pool[f]),
                         sharing_maternal_run=one.get(f, "")))
    for r in inter:
        audit.append(dict(contrast=rows[-1]["contrast"], run=r, family=FAM_OF[r],
                          correct_baseline=ha[r], correct_alternative=hb[r],
                          n_detected_baseline=len(COND[a]["det"][r]),
                          n_detected_alternative=len(COND[b]["det"][r])))

pd.DataFrame(rows).to_csv("tableS13_paired.csv", index=False)
pd.DataFrame(audit).to_csv("tableS13_run_level_audit.csv", index=False)
pd.DataFrame(used).to_csv("tableS13_maternal_inputs.csv", index=False)

st = []
for r in sorted(set(CHILD) | {x for f in FAMS for x in MOM_ALL[f]}):
    row = dict(run=r, role="Child" if r in CHILD else "Mother", family=FAM_OF.get(r))
    for name, _ in CONDITIONS:
        C = COND[name]
        row["%s_status" % name] = ("not_profiled" if r not in C["profiled"]
                                   else "profiled_zero_detections" if r in C["empty"]
                                   else "profiled")
        row["%s_n_detected" % name] = len(C["det"].get(r, ()))
    st.append(row)
pd.DataFrame(st).to_csv("tableS13_profile_status.csv", index=False)
json.dump(dict(min_reads=MIN_READS, breadth=BREADTH, min_viruses=MIN_VIRUSES, B=B, seed=SEED,
               families=len(FAMS), child_runs=len(CHILD),
               viral_table_glob="*.virus.tsv.gz"),
          open("processing_paired_meta.json", "w"), indent=1)
print("\nwrote tableS13_paired.csv tableS13_run_level_audit.csv tableS13_maternal_inputs.csv tableS13_profile_status.csv processing_paired_meta.json")
