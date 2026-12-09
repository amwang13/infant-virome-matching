"""Two tests Codex asked for.

A. Temporal direction. If children acquire from the mother, a mother sample taken
   BEFORE/AT the child's first sample should predict the child's virome at least as
   well as a LATER maternal sample. If a later maternal sample predicts equally or
   better, shared ongoing environment is the more parsimonious reading. This is the
   only test in these data that speaks to direction at all.

B. Q4 interaction. Codex: the rare-stratum persistence result needs a formal
   maternal-status x prevalence-stratum interaction, not three separate strata.
   Fitted as a child-blocked permutation of the interaction contrast:
   (maternal - non-maternal) in rare  MINUS  (maternal - non-maternal) in common.
   Permuting maternal status WITHIN child and WITHIN stratum destroys the
   interaction while preserving every marginal.
"""
import sys, os, glob
import numpy as np, pandas as pd
from math import erfc, sqrt

PROF, META = sys.argv[1], sys.argv[2]
MIN_READS, BREADTH = 3_000_000, 0.50
rs = np.random.RandomState(20260811)

M = pd.read_csv(META, sep="\t")
ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
M["family"], M["role"], M["tp"] = ex[0], ex[1], ex[2]
M = M.dropna(subset=["family", "role"])
M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
M = M[M.read_count >= MIN_READS]

det = {}
for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
    run = os.path.basename(f).split(".")[0]
    try: d = pd.read_csv(f, sep="\t")
    except Exception: continue
    cf = [c for c in d.columns if "covered fraction" in c.lower()]
    if not cf: continue
    det[run] = set(d.loc[d[cf[0]] >= BREADTH, d.columns[0]].astype(str))
M = M[M.run_accession.isin(det)]

print("=== maternal timepoints available ===", flush=True)
print(M[M.role == "Mother"].tp.value_counts().to_dict(), flush=True)
print("=== child timepoints ===", flush=True)
print(M[M.role == "Child"].tp.value_counts().to_dict(), flush=True)

MORD = {"Gest": 0, "Gestation": 0, "Birth": 1, "3 months": 2}
CORD = {"Birth": 0, "14 days": 1, "1 month": 2, "2 months": 3, "3 months": 4}
mom = M[M.role == "Mother"].copy()
mom["ord"] = mom.tp.map(lambda t: MORD.get(str(t).strip(), np.nan))
kid = M[M.role == "Child"].copy()
kid["ord"] = kid.tp.map(lambda t: CORD.get(str(t).strip(), np.nan))
kid = kid[kid["ord"] >= 1].dropna(subset=["ord"])
mom = mom.dropna(subset=["ord"])

# ---------- A. temporal direction ----------
fams = sorted(set(mom.family) & set(kid.family))
rows = []
for fam in fams:
    mg = mom[mom.family == fam].sort_values("ord")
    kg = kid[kid.family == fam].sort_values("ord")
    if len(mg) < 2 or not len(kg): continue
    early = det[mg.iloc[0].run_accession]
    late = det[mg.iloc[-1].run_accession]
    if mg.iloc[0]["ord"] == mg.iloc[-1]["ord"]: continue
    k = det[kg.iloc[0].run_accession]           # child's FIRST post-birth sample
    if len(k) < 5 or len(early) < 5 or len(late) < 5: continue
    rows.append(dict(family=fam, n_kid=len(k),
                     early_tp=mg.iloc[0].tp, late_tp=mg.iloc[-1].tp,
                     f_early=len(k & early)/len(k), f_late=len(k & late)/len(k),
                     n_early=len(early), n_late=len(late)))
A = pd.DataFrame(rows)
print("\n=== A. temporal direction (n=%d families with >=2 maternal timepoints) ===" % len(A), flush=True)
if len(A) >= 6:
    print("  maternal timepoints used: %s -> %s"
          % (A.early_tp.value_counts().to_dict(), A.late_tp.value_counts().to_dict()), flush=True)
    print("  child's first sample shared with EARLY mother %.4f | LATE mother %.4f"
          % (A.f_early.median(), A.f_late.median()), flush=True)
    print("  maternal set sizes: early %d | late %d (a size difference alone can drive this)"
          % (int(A.n_early.median()), int(A.n_late.median())), flush=True)
    d = (A.f_early - A.f_late).values
    nz = d[d != 0]
    if len(nz) >= 6:
        rk = pd.Series(np.abs(nz)).rank().values
        W = float(np.sum(rk[nz > 0])); n = len(nz)
        z = (W - n*(n+1)/4)/np.sqrt(n*(n+1)*(2*n+1)/24)
        print("  early > late in %d/%d families | paired Wilcoxon p=%.4g"
              % (int((d > 0).sum()), len(d), erfc(abs(z)/sqrt(2))), flush=True)
    print("  reading: early >> late supports acquisition; early ~ late is equally consistent", flush=True)
    print("           with ongoing shared exposure and does NOT establish direction.", flush=True)
    A.to_csv("temporal_direction.csv", index=False)
else:
    print("  too few families with two maternal timepoints", flush=True)

# ---------- B. Q4 interaction ----------
one = {f: det[g.sort_values("read_count", ascending=False).run_accession.iloc[0]]
       for f, g in mom.groupby("family")}
cnt = {}
for s in one.values():
    for g in s: cnt[g] = cnt.get(g, 0) + 1
prev = {g: c/len(one) for g, c in cnt.items()}
pairs = []
for fam, g in kid.groupby("family"):
    if fam not in one or g["ord"].nunique() < 2: continue
    g = g.sort_values("ord")
    pairs.append((fam, g.iloc[0].run_accession, g.iloc[-1].run_accession))

rows = []
for fam, r0, r1 in pairs:
    s0, s1 = det[r0], det[r1]
    mset = one[fam]
    for g in s0:
        p = prev.get(g, 0)
        rows.append(dict(family=fam, mat=int(g in mset), kept=int(g in s1),
                         st="rare" if p <= .1 else ("uncommon" if p <= .3 else "common")))
G = pd.DataFrame(rows)
print("\n=== B. Q4 maternal x stratum interaction (%d strain-observations, %d children) ==="
      % (len(G), G.family.nunique()), flush=True)

def contrast(matcol):
    out = {}
    for st in ["rare", "common"]:
        s = G[G.st == st]
        a = s.kept[matcol[s.index] == 1]; b = s.kept[matcol[s.index] == 0]
        if len(a) < 20 or len(b) < 20: return np.nan
        out[st] = a.mean() - b.mean()
    return out["rare"] - out["common"]

obs = contrast(G.mat)
null = []
for _ in range(2000):
    perm = G.groupby(["family", "st"]).mat.transform(
        lambda v: pd.Series(rs.permutation(v.values), index=v.index))
    v = contrast(perm)
    if v == v: null.append(v)
null = np.array(null)
print("  observed interaction (rare effect - common effect) %+.4f" % obs, flush=True)
print("  null %+.4f [%.4f, %.4f] | p=%.4f"
      % (np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5),
         (1 + (null >= obs).sum())/(len(null)+1)), flush=True)
