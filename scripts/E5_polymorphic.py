"""Restrict the strain comparison to positions that actually vary between people.

E4 compared every jointly-called position, so the unrelated baseline sits near 99% simply because
most positions are invariant across the whole cohort. Agreement at an invariant site carries no
information about who a virus came from. This pass keeps, per genome, only positions where at
least two different bases are seen across all individuals carrying that genome, and recomputes
the same own-versus-unrelated contrast on those sites alone.

The polymorphic set is defined ACROSS ALL individuals, before any own/unrelated split, so the
definition cannot favour either arm.

Usage: python3 E5_polymorphic.py <consdir> <meta.tsv> [min_shared_polymorphic]
"""
import sys, glob, os, json, gzip
from collections import defaultdict
import numpy as np
import pandas as pd

CONS, META = sys.argv[1], sys.argv[2]
MIN_POS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
rs = np.random.RandomState(20260813)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"] = ex[0], ex[1]
M = M.dropna(subset=["family", "role"])
role = dict(zip(M.run_accession, M.role))
fam = dict(zip(M.run_accession, M.family))

files = {os.path.basename(f).split(".")[0]: f
         for f in sorted(glob.glob(os.path.join(CONS, "*.cons.tsv.gz")))}
files = {r: f for r, f in files.items() if r in role}

gen_runs = defaultdict(set)
for r, f in files.items():
    with gzip.open(f, "rt") as fh:
        next(fh, None)
        seen = set()
        for line in fh:
            seen.add(line.split("\t", 1)[0])
        for g in seen:
            gen_runs[g].add(r)

usable = [g for g, rr in gen_runs.items()
          if ({fam[r] for r in rr if role[r] == "Child"} & {fam[r] for r in rr if role[r] == "Mother"})]
print("genomes to scan: %d" % len(usable), flush=True)

def load_genome(g):
    out = {}
    for r in gen_runs[g]:
        rows = []
        with gzip.open(files[r], "rt") as fh:
            next(fh, None)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if p[0] != g:
                    continue
                rows.append((int(p[1]), int(p[2]), p[3]))
        if rows:
            out[r] = pd.DataFrame(rows, columns=["pos", "depth", "base"])
    return out

rows = []
poly_counts = []
for i, g in enumerate(usable):
    calls = load_genome(g)
    # polymorphic positions: >1 distinct base across ALL individuals on this genome
    tally = defaultdict(set)
    for r, d in calls.items():
        for pos, base in zip(d.pos.values, d.base.values):
            tally[pos].add(base)
    poly = {p for p, bs in tally.items() if len(bs) > 1}
    poly_counts.append((g, len(tally), len(poly)))
    if len(poly) < MIN_POS:
        continue
    sub = {r: d[d.pos.isin(poly)] for r, d in calls.items()}
    mom = {}
    for r in [r for r in sub if role[r] == "Mother"]:
        f = fam[r]
        if f not in mom:
            mom[f] = sub[r]
        else:
            both = pd.concat([mom[f], sub[r]])
            mom[f] = both.sort_values("depth").drop_duplicates("pos", keep="last")
    for r in [r for r in sub if role[r] == "Child"]:
        kf = fam[r]
        if kf not in mom:
            continue
        for f2, other in mom.items():
            j = sub[r].merge(other, on="pos", suffixes=("_a", "_b"))
            if len(j) < MIN_POS:
                continue
            rows.append((r, kf, g, "own" if f2 == kf else "unrelated", f2,
                         float((j.base_a == j.base_b).mean()), int(len(j)),
                         float(np.minimum(j.depth_a, j.depth_b).median())))
    if (i + 1) % 50 == 0:
        print("  %d/%d genomes, %d comparisons" % (i + 1, len(usable), len(rows)), flush=True)

P = pd.DataFrame(poly_counts, columns=["genome", "n_called", "n_polymorphic"])
P.to_csv("polymorphic_sites.csv", index=False)
print("\npolymorphic positions per genome: median %d of %d called (%.1f%%)"
      % (P.n_polymorphic.median(), P.n_called.median(),
         100 * P.n_polymorphic.sum() / max(1, P.n_called.sum())), flush=True)

A = pd.DataFrame(rows, columns=["run", "family", "genome", "rel", "mother_family",
                                "agreement", "n_pos", "dep_min"])
if not len(A):
    raise SystemExit("no comparisons reached %d shared polymorphic positions" % MIN_POS)
A.to_csv("strain_polymorphic.csv", index=False)
o = A[A.rel == "own"].agreement; u = A[A.rel == "unrelated"].agreement
print("\ncomparisons on polymorphic sites: %d own, %d unrelated | genomes %d | children %d"
      % (len(o), len(u), A.genome.nunique(), A.run.nunique()), flush=True)
print("agreement: own median %.4f (IQR %.4f-%.4f) | unrelated median %.4f (IQR %.4f-%.4f)"
      % (o.median(), o.quantile(.25), o.quantile(.75),
         u.median(), u.quantile(.25), u.quantile(.75)), flush=True)
print("identical on all shared polymorphic sites: own %.1f%% | unrelated %.1f%%"
      % (100 * (o == 1).mean(), 100 * (u == 1).mean()), flush=True)

def contrast(assign, restrict=None):
    per = {}
    for r in (restrict if restrict is not None else A.run.unique()):
        d = A[A.run == r]
        if not len(d):
            continue
        tgt = assign[d.family.iloc[0]]
        ow = d[d.mother_family == tgt].agreement
        un = d[d.mother_family != tgt].agreement
        if not len(ow) or not len(un):
            continue
        per[r] = float(ow.median() - un.median())
    return (float(np.median(list(per.values()))) if per else float("nan")), per

fams = sorted(A.family.unique())
obs, per = contrast({f: f for f in fams})
FIXED = sorted(per.keys())
print("\nper-child contrast %+.4f | %d of %d children positive"
      % (obs, sum(1 for v in per.values() if v > 0), len(per)), flush=True)

B = 2000
null, nused = [], []
for _ in range(B):
    v, p_ = contrast(dict(zip(fams, rs.permutation(fams))), restrict=FIXED)
    if v == v:
        null.append(v); nused.append(len(p_))
null = np.array(null)
p = (1 + (null >= obs).sum()) / (len(null) + 1)
print("null child counts: median %d of %d (min %d)"
      % (int(np.median(nused)), len(FIXED), int(np.min(nused))), flush=True)
print("null median %+.4f [%+.4f, %+.4f] | p=%.4f (B=%d)"
      % (np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5), p, len(null)), flush=True)

A["dq"] = pd.qcut(A.dep_min.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
print("\nby joint-depth quartile:", flush=True)
for q, gg in A.groupby("dq", observed=True):
    oo = gg[gg.rel == "own"].agreement; uu = gg[gg.rel == "unrelated"].agreement
    if not len(oo) or not len(uu):
        continue
    print("  %s (dep %.0f-%.0f): own %.4f (n=%d) | unrelated %.4f (n=%d) | diff %+.4f"
          % (q, gg.dep_min.min(), gg.dep_min.max(), oo.median(), len(oo),
             uu.median(), len(uu), oo.median() - uu.median()), flush=True)

json.dump(dict(n_own=int(len(o)), n_unrelated=int(len(u)), n_genomes=int(A.genome.nunique()),
               n_children=int(A.run.nunique()), n_families=int(A.family.nunique()),
               own_median=float(o.median()), unrelated_median=float(u.median()),
               own_iqr=[float(o.quantile(.25)), float(o.quantile(.75))],
               unrelated_iqr=[float(u.quantile(.25)), float(u.quantile(.75))],
               own_identical_frac=float((o == 1).mean()), unrel_identical_frac=float((u == 1).mean()),
               contrast=float(obs), n_positive=int(sum(1 for v in per.values() if v > 0)),
               n_children_paired=len(FIXED), null_median=float(np.median(null)),
               null_lo=float(np.percentile(null, 2.5)), null_hi=float(np.percentile(null, 97.5)),
               p_empirical=float(p), B=int(len(null)), min_positions=MIN_POS,
               median_polymorphic_per_genome=float(P.n_polymorphic.median())),
          open("strain_poly_summary.json", "w"), indent=1)
print("\nwrote strain_polymorphic.csv polymorphic_sites.csv strain_poly_summary.json", flush=True)
