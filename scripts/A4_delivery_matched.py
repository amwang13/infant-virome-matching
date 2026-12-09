"""The delivery contrast is confounded by richness. Re-test it properly.

R3/R4 showed C-section children carry 36.5 vOTUs median versus 87.8 for vaginal, at
equal sequencing depth, and their sharing with UNRELATED mothers collapses too
(0.0031 vs 0.1266). So the raw "own-mother excess vanishes after C-section" is at
least partly "these children have far fewer detected viruses", which depresses every
sharing fraction including the null one.

Three ways to separate them:

M1 Ratio rather than difference: own / unrelated per child. A child with few viruses
   has both terms depressed, so the ratio is far less richness-sensitive.
M2 Richness-matched vaginal subset: draw vaginal children matched to C-section
   children on log richness, then recompute the contrast.
M3 Rarefaction: subsample every child's detected set to a common size and recompute.

If the contrast survives all three, delivery mode is doing real work. If it vanishes,
the honest statement is that C-section children in this cohort are too sparsely
detected to test, and the delivery claim must be dropped.
"""
import sys, os, glob
import numpy as np, pandas as pd

W = sys.argv[1]
PROF = os.path.join(W, "prof")
MIN_READS, BREADTH = 3_000_000, 0.50
rs = np.random.RandomState(20260811)

F = pd.read_csv(os.path.join(W, "cohort_covariates.tsv"), sep="\t")
F["read_count"] = pd.to_numeric(F.get("read_count"), errors="coerce")
if F.read_count.isna().all():
    mi = pd.read_csv(os.path.join(W, "mi.tsv"), sep="\t")
    F = F.drop(columns=["read_count"]).merge(mi[["run_accession", "read_count"]],
                                             on="run_accession", how="left")
    F["read_count"] = pd.to_numeric(F.read_count, errors="coerce")
F = F[F.read_count >= MIN_READS]
F["delivery"] = F.health_state.astype(str).str.extract(r'birth-delivery-mode:\s*(.+)$')[0].str.strip()

det = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try: d = pd.read_csv(f, sep="\t")
    except Exception: continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    if not cf: continue
    det[run] = set(d.loc[d[cf[0]] >= BREADTH, d.columns[0]].astype(str))
F = F[F.run_accession.isin(det)]
moms, kid = F[F.role == "Mother"], F[F.role == "Child"]
one = {f: det[g.sort_values("read_count", ascending=False).run_accession.iloc[0]]
       for f, g in moms.groupby("family")}
fam_mode = F.dropna(subset=["delivery"])
fam_mode = fam_mode[fam_mode.delivery.isin(["Vaginal", "C-section"])]
fam_mode = fam_mode.groupby("family").delivery.agg(lambda v: v.mode().iloc[0]).to_dict()

def metrics(kset, fam):
    own = len(kset & one[fam])/len(kset)
    un = float(np.mean([len(kset & one[f])/len(kset) for f in one if f != fam]))
    return own, un

rows = []
for _, r in kid.iterrows():
    if r.family not in one or r.family not in fam_mode: continue
    kset = det[r.run_accession]
    if len(kset) < 5: continue
    own, un = metrics(kset, r.family)
    rows.append(dict(run=r.run_accession, family=r.family, mode=fam_mode[r.family],
                     rich=len(kset), own=own, unrel=un, exc=own-un,
                     ratio=(own+1e-6)/(un+1e-6)))
E = pd.DataFrame(rows)
print("children: %s" % E["mode"].value_counts().to_dict(), flush=True)
print("richness: vaginal %.0f | C-section %.0f"
      % (E.loc[E["mode"]=="Vaginal","rich"].median(), E.loc[E["mode"]=="C-section","rich"].median()), flush=True)

def fam_perm(df, col, B=20000):
    f = df.groupby(["family","mode"], as_index=False)[col].median()
    va = f.loc[f["mode"]=="Vaginal", col].values; cs = f.loc[f["mode"]=="C-section", col].values
    if len(cs) < 2: return np.nan, np.nan, np.nan
    obs = float(np.median(va) - np.median(cs))
    pool = np.concatenate([va, cs]); n = len(cs); null = []
    for _ in range(B):
        idx = rs.choice(len(pool), n, replace=False)
        m = np.zeros(len(pool), bool); m[idx] = True
        null.append(float(np.median(pool[~m]) - np.median(pool[m])))
    null = np.array(null)
    return obs, float(np.median(null)), (1 + (null >= obs).sum())/(len(null)+1)

print("\n=== M1 ratio (own/unrelated), family level ===", flush=True)
f = E.groupby(["family","mode"], as_index=False).ratio.median()
for m, g in f.groupby("mode"):
    print("  %-10s n=%d families | median ratio %.2f" % (m, len(g), g.ratio.median()), flush=True)
o, n_, p = fam_perm(E, "ratio")
print("  vaginal - C-section = %+.3f | null %+.3f | p=%.4f" % (o, n_, p), flush=True)

print("\n=== M2 richness-matched vaginal subset ===", flush=True)
cs = E[E["mode"]=="C-section"]; va = E[E["mode"]=="Vaginal"]
lr_cs = np.log10(cs.rich.values)
keep = []
used = set()
for t in lr_cs:
    cand = va[~va.run.isin(used)]
    if not len(cand): break
    j = (np.abs(np.log10(cand.rich.values) - t)).argmin()
    row = cand.iloc[j]; used.add(row.run); keep.append(row)
VM = pd.DataFrame(keep)
print("  matched vaginal n=%d | richness %.0f vs C-section %.0f"
      % (len(VM), VM.rich.median(), cs.rich.median()), flush=True)
if len(VM) >= 5:
    sub = pd.concat([VM, cs])
    for m, g in sub.groupby("mode"):
        print("  %-10s excess %+.4f | ratio %.2f" % (m, g.exc.median(), g.ratio.median()), flush=True)
    o, n_, p = fam_perm(sub, "exc")
    print("  matched excess contrast %+.4f | null %+.4f | p=%.4f" % (o, n_, p), flush=True)
    o, n_, p = fam_perm(sub, "ratio")
    print("  matched ratio  contrast %+.3f | null %+.3f | p=%.4f" % (o, n_, p), flush=True)

print("\n=== M3 rarefaction to a common detected-set size ===", flush=True)
nmin = int(min(E.rich.min(), 30))
nmin = max(nmin, 10)
print("  rarefying every child to %d vOTUs (200 draws)" % nmin, flush=True)
res = []
for _ in range(200):
    rr = []
    for _, r in E.iterrows():
        ks = det[r.run]
        if len(ks) < nmin: continue
        sub = set(rs.choice(sorted(ks), nmin, replace=False))
        own, un = metrics(sub, r.family)
        rr.append(dict(family=r.family, mode=r["mode"], exc=own-un))
    D = pd.DataFrame(rr)
    f = D.groupby(["family","mode"], as_index=False).exc.median()
    v = f.loc[f["mode"]=="Vaginal","exc"].values; c = f.loc[f["mode"]=="C-section","exc"].values
    if len(c) >= 2: res.append((float(np.median(v)), float(np.median(c))))
if res:
    v_ = np.array([a for a, _ in res]); c_ = np.array([b for _, b in res])
    print("  rarefied excess: vaginal %+.4f [%.4f, %.4f] | C-section %+.4f [%.4f, %.4f]"
          % (np.median(v_), np.percentile(v_,2.5), np.percentile(v_,97.5),
             np.median(c_), np.percentile(c_,2.5), np.percentile(c_,97.5)), flush=True)
    print("  overlap of intervals: %s" % ("YES - contrast not resolved"
          if np.percentile(c_,97.5) >= np.percentile(v_,2.5) else "NO - contrast survives"), flush=True)
E.to_csv(os.path.join(W, "delivery_matched.csv"), index=False)
