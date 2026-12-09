"""How many child-mother pairs could a strain-level comparison actually use?

A shared vOTU only supports a consensus/SNV comparison if BOTH members have enough depth on that
same genome. This counts the qualifying pairs at several depth thresholds before any re-alignment
is run, so the decision to spend the compute rests on the answer rather than on optimism.

Detection uses the paper's rule (50% breadth). The extra requirement is mean depth on the shared
genome, which is what limits variant calling. The unrelated control arm is counted the same way,
because a strain-identity claim needs both arms.

Usage: python3 E1_snv_feasibility.py <profdir> <meta.tsv>
"""
import sys, glob, os, json
import numpy as np
import pandas as pd

PROF, META = sys.argv[1], sys.argv[2]
MIN_READS = 3_000_000
BREADTH = 0.5

prof = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try:
        d = pd.read_csv(f, sep="\t")
    except Exception:
        continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    mn = [c for c in d.columns if c.lower().endswith("mean") and "trimmed" not in c.lower()]
    gc = [c for c in d.columns if c.lower() in ("contig", "genome", "sequence")] or [d.columns[0]]
    if not cf or not mn:
        continue
    k = d[d[cf[0]] >= BREADTH]
    prof[run] = dict(zip(k[gc[0]].astype(str),
                         zip(k[cf[0]].astype(float), k[mn[0]].astype(float))))
print("runs profiled: %d" % len(prof), flush=True)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"], M["tp"] = ex[0], ex[1], ex[2]
M = M.dropna(subset=["family", "role"]).copy()
M["rc"] = pd.to_numeric(M.read_count, errors="coerce")
M = M[(M.rc >= MIN_READS) & (M.run_accession.isin(prof))]
mom = M[M.role == "Mother"]; kid = M[M.role == "Child"]
fams = sorted(set(mom.family) & set(kid.family))
print("families with both: %d" % len(fams), flush=True)

MOMD = {}
for f in fams:
    best = {}
    for r in mom.loc[mom.family == f, "run_accession"]:
        for g, (cfv, dep) in prof[r].items():
            if g not in best or dep > best[g][1]:
                best[g] = (cfv, dep)
    MOMD[f] = best
KID = [(f, r) for f in fams for r in kid.loc[kid.family == f, "run_accession"]]
print("child runs: %d" % len(KID), flush=True)

rows = []
for f, r in KID:
    for g, (cfk, depk) in prof[r].items():
        mm = MOMD[f].get(g)
        if mm is None:
            continue
        rows.append(dict(family=f, run=r, genome=g, dep_child=depk, dep_mother=mm[1],
                         cf_child=cfk, cf_mother=mm[0]))
S = pd.DataFrame(rows)
print("\nshared (child, mother, genome) triples at 50%% breadth in both: %d" % len(S), flush=True)
if not len(S):
    raise SystemExit("no shared genomes; strain comparison impossible")
S["dep_min"] = S[["dep_child", "dep_mother"]].min(axis=1)
S.to_csv("snv_shared_depth.csv", index=False)

ctrl = []
for f, r in KID:
    for g, (cfk, depk) in prof[r].items():
        for f2 in fams:
            if f2 == f:
                continue
            mm = MOMD[f2].get(g)
            if mm is None:
                continue
            ctrl.append((f, r, f2, g, min(depk, mm[1])))
C = pd.DataFrame(ctrl, columns=["family", "run", "mother_family", "genome", "dep_min"])
C.to_csv("snv_control_depth.csv", index=False)

print("\n%-9s %9s %9s %9s %9s %12s" %
      ("min dep", "own", "genomes", "families", "runs", "unrelated"), flush=True)
out = {}
for thr in (1, 2, 5, 10, 20, 50):
    q = S[S.dep_min >= thr]
    u = C[C.dep_min >= thr]
    out[str(thr)] = dict(own_triples=int(len(q)), genomes=int(q.genome.nunique()),
                         families=int(q.family.nunique()), child_runs=int(q.run.nunique()),
                         unrelated_triples=int(len(u)),
                         unrelated_genomes=int(u.genome.nunique()))
    print("%-9d %9d %9d %9d %9d %12d"
          % (thr, len(q), q.genome.nunique(), q.family.nunique(), q.run.nunique(), len(u)), flush=True)

print("\ndepth distribution of shared own-mother triples:", flush=True)
print("  " + "  ".join("%s=%.1f" % (k, v) for k, v in
      S.dep_min.describe(percentiles=[.25, .5, .75, .9]).round(2).to_dict().items()), flush=True)
json.dump(out, open("snv_feasibility.json", "w"), indent=1)
print("\nwrote snv_shared_depth.csv snv_control_depth.csv snv_feasibility.json", flush=True)
