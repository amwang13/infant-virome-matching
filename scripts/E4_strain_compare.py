"""Is a shared vOTU the SAME strain in a child and their own mother?

Same test as E3 but memory-bounded: the 149 consensus files hold ~70M rows, which does not fit
alongside a per-family merge, so this pass indexes by genome and processes ONE genome at a time.

For every (child, mother, genome) triple where both have consensus calls, compute the fraction of
jointly-called positions that agree. If a shared virus is the same strain, own-mother pairs should
agree near the error floor; if the child merely acquired the same species elsewhere, own-mother
agreement should look like unrelated agreement.

Design points that decide whether the result means anything:
  * Only positions called in BOTH members count, with a minimum number of such positions, so
    agreement is never computed on a handful of sites.
  * The unrelated arm uses the SAME genomes as the own arm, so the arms are not comparing
    different viruses.
  * Statistic is the median over children of (own - median unrelated); the null permutes which
    mother belongs to which family, on a FIXED child set so observed and null share a denominator.
  * Low depth inflates disagreement, so agreement is also reported by joint-depth quartile.

Usage: python3 E4_strain_compare.py <consdir> <meta.tsv> [min_shared_positions]
"""
import sys, glob, os, json, gzip
from collections import defaultdict
import numpy as np
import pandas as pd

CONS, META = sys.argv[1], sys.argv[2]
MIN_POS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
rs = np.random.RandomState(20260812)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"] = ex[0], ex[1]
M = M.dropna(subset=["family", "role"])
role = dict(zip(M.run_accession, M.role))
fam = dict(zip(M.run_accession, M.family))

files = {os.path.basename(f).split(".")[0]: f
         for f in sorted(glob.glob(os.path.join(CONS, "*.cons.tsv.gz")))}
files = {r: f for r, f in files.items() if r in role}
print("runs with consensus: %d (%d mothers, %d children)"
      % (len(files), sum(1 for r in files if role[r] == "Mother"),
         sum(1 for r in files if role[r] == "Child")), flush=True)

# pass 1: which genomes appear in which runs, without holding any calls
gen_runs = defaultdict(set)
for r, f in files.items():
    with gzip.open(f, "rt") as fh:
        next(fh, None)
        seen = set()
        for line in fh:
            g = line.split("\t", 1)[0]
            if g not in seen:
                seen.add(g)
        for g in seen:
            gen_runs[g].add(r)
print("genomes with calls: %d" % len(gen_runs), flush=True)

# a genome is usable only if some family has BOTH a child and a mother on it
usable = []
for g, rr in gen_runs.items():
    kf = {fam[r] for r in rr if role[r] == "Child"}
    mf = {fam[r] for r in rr if role[r] == "Mother"}
    if kf & mf:
        usable.append(g)
print("genomes with at least one child-mother family: %d" % len(usable), flush=True)

def load_genome(g):
    """{run: DataFrame(pos, depth, base)} for one genome only."""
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

def agree(a, b):
    j = a.merge(b, on="pos", suffixes=("_a", "_b"))
    if len(j) < MIN_POS:
        return None
    return (float((j.base_a == j.base_b).mean()), int(len(j)),
            float(np.minimum(j.depth_a, j.depth_b).median()))

rows = []
for i, g in enumerate(usable):
    calls = load_genome(g)
    # merge each mother's timepoints, keeping the deepest call per position
    mom = {}
    for r in [r for r in calls if role[r] == "Mother"]:
        f = fam[r]
        if f not in mom:
            mom[f] = calls[r]
        else:
            both = pd.concat([mom[f], calls[r]])
            mom[f] = both.sort_values("depth").drop_duplicates("pos", keep="last")
    for r in [r for r in calls if role[r] == "Child"]:
        kf = fam[r]
        if kf not in mom:
            continue
        res = agree(calls[r], mom[kf])
        if res is None:
            continue
        rows.append((r, kf, g, "own", kf, res[0], res[1], res[2]))
        for f2, other in mom.items():
            if f2 == kf:
                continue
            r2 = agree(calls[r], other)
            if r2 is None:
                continue
            rows.append((r, kf, g, "unrelated", f2, r2[0], r2[1], r2[2]))
    if (i + 1) % 50 == 0:
        print("  %d/%d genomes, %d comparisons" % (i + 1, len(usable), len(rows)), flush=True)

A = pd.DataFrame(rows, columns=["run", "family", "genome", "rel", "mother_family",
                                "agreement", "n_pos", "dep_min"])
if not len(A):
    raise SystemExit("no comparisons reached %d jointly-called positions" % MIN_POS)
A.to_csv("strain_agreement.csv", index=False)
print("\ncomparisons: %d own, %d unrelated | genomes %d | child runs %d | families %d"
      % ((A.rel == "own").sum(), (A.rel == "unrelated").sum(), A.genome.nunique(),
         A.run.nunique(), A.family.nunique()), flush=True)

o = A[A.rel == "own"].agreement; u = A[A.rel == "unrelated"].agreement
print("\nagreement: own median %.5f (IQR %.5f-%.5f) | unrelated median %.5f (IQR %.5f-%.5f)"
      % (o.median(), o.quantile(.25), o.quantile(.75),
         u.median(), u.quantile(.25), u.quantile(.75)), flush=True)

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
print("\nper-child own-minus-unrelated agreement: median %+.5f | %d of %d children positive"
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
print("null median %+.5f [%+.5f, %+.5f] | p=%.4f (B=%d)"
      % (np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5), p, len(null)), flush=True)

A["dq"] = pd.qcut(A.dep_min.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
print("\nagreement by joint-depth quartile:", flush=True)
for q, gg in A.groupby("dq", observed=True):
    oo = gg[gg.rel == "own"].agreement; uu = gg[gg.rel == "unrelated"].agreement
    if not len(oo) or not len(uu):
        continue
    print("  %s (dep %.0f-%.0f): own %.5f (n=%d) | unrelated %.5f (n=%d) | diff %+.5f"
          % (q, gg.dep_min.min(), gg.dep_min.max(), oo.median(), len(oo),
             uu.median(), len(uu), oo.median() - uu.median()), flush=True)

json.dump(dict(n_own=int((A.rel == "own").sum()), n_unrelated=int((A.rel == "unrelated").sum()),
               n_genomes=int(A.genome.nunique()), n_children=int(A.run.nunique()),
               n_families=int(A.family.nunique()),
               own_median=float(o.median()), unrelated_median=float(u.median()),
               own_iqr=[float(o.quantile(.25)), float(o.quantile(.75))],
               unrelated_iqr=[float(u.quantile(.25)), float(u.quantile(.75))],
               contrast=float(obs), n_positive=int(sum(1 for v in per.values() if v > 0)),
               n_children_paired=len(FIXED), null_median=float(np.median(null)),
               null_lo=float(np.percentile(null, 2.5)), null_hi=float(np.percentile(null, 97.5)),
               p_empirical=float(p), B=int(len(null)), min_positions=MIN_POS),
          open("strain_summary.json", "w"), indent=1)
print("\nwrote strain_agreement.csv strain_summary.json", flush=True)
