"""The delivery-mode contrast rests on 4 C-section families. Stress it.

The per-child test (p=0.0002) treats 16 C-section child runs as independent, but they
come from 4 families and multiple timepoints per child. The honest unit is the family.
Four checks:

R1 Family-level: one value per family (median of its children), then a permutation of
   the delivery label across families. With 28 vs 4 families this is nearly the
   smallest testable contrast; report the exact permutation p, which has a hard floor.
R2 Leave-one-family-out on the C-section side: drop each C-section family in turn and
   see whether the contrast survives all four.
R3 Confound check: do C-section families differ in maternal detected-set size, child
   richness, or depth? If they are simply shallower, the null excess is technical.
R4 Are C-section children merely lower on EVERYTHING, or specifically on own-mother
   sharing? Compare their unrelated-mother sharing to vaginal children's — that
   should be similar if the effect is specific to kinship.
"""
import sys, os, glob, itertools
import numpy as np, pandas as pd

W = sys.argv[1]
PROF = os.path.join(W, "prof")
MIN_READS, BREADTH = 3_000_000, 0.50
rs = np.random.RandomState(20260811)

F = pd.read_csv(os.path.join(W, "cohort_covariates.tsv"), sep="\t")
F["read_count"] = pd.to_numeric(F.get("read_count"), errors="coerce")
if F.read_count.isna().all():
    mi = pd.read_csv(os.path.join(W, "mi.tsv"), sep="\t")
    F = F.drop(columns=[c for c in F.columns if c == "read_count"]).merge(
        mi[["run_accession", "read_count"]], on="run_accession", how="left")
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
mdepth = {f: float(g.read_count.max()) for f, g in moms.groupby("family")}

rows = []
for _, r in kid.iterrows():
    fam = r.family
    if fam not in one: continue
    kset = det[r.run_accession]
    if len(kset) < 5: continue
    own = len(kset & one[fam])/len(kset)
    un = [len(kset & one[f])/len(kset) for f in one if f != fam]
    rows.append(dict(run=r.run_accession, family=fam, own=own, unrel=float(np.mean(un)),
                     exc=own - float(np.mean(un)), rich=len(kset), dep=r.read_count))
E = pd.DataFrame(rows)
fam_mode = F.dropna(subset=["delivery"])
fam_mode = fam_mode[fam_mode.delivery.isin(["Vaginal", "C-section"])]
fam_mode = fam_mode.groupby("family").delivery.agg(lambda v: v.mode().iloc[0]).to_dict()
E["mode"] = E.family.map(fam_mode)
E = E.dropna(subset=["mode"])

F2 = E.groupby(["family", "mode"], as_index=False).agg(
    exc=("exc", "median"), own=("own", "median"), unrel=("unrel", "median"),
    rich=("rich", "median"), dep=("dep", "median"), n_kid=("run", "size"))
F2["msize"] = F2.family.map(lambda f: len(one[f]))
F2["mdep"] = F2.family.map(mdepth)
print("families: %s" % F2["mode"].value_counts().to_dict(), flush=True)
for m, g in F2.groupby("mode"):
    print("  %-10s n=%d families | family-median excess %+.4f | %d/%d positive"
          % (m, len(g), g.exc.median(), int((g.exc > 0).sum()), len(g)), flush=True)

# ---- R1 family-level exact permutation ----
va = F2.loc[F2["mode"] == "Vaginal", "exc"].values
cs = F2.loc[F2["mode"] == "C-section", "exc"].values
obs = float(np.median(va) - np.median(cs))
pool = np.concatenate([va, cs]); n_cs = len(cs)
allc = list(itertools.combinations(range(len(pool)), n_cs))
print("\n=== R1 family-level permutation (exact over %d assignments) ===" % len(allc), flush=True)
null = []
for idx in allc:
    m = np.zeros(len(pool), bool); m[list(idx)] = True
    null.append(float(np.median(pool[~m]) - np.median(pool[m])))
null = np.array(null)
p = (1 + (null >= obs).sum())/(len(null)+1)
print("  observed vaginal-minus-C-section %+.4f | null %+.4f [%.4f, %.4f] | exact p=%.4f"
      % (obs, np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5), p), flush=True)
print("  floor for %d-of-%d assignment: %.4f" % (n_cs, len(pool), 1/(len(allc)+1)), flush=True)

# ---- R2 leave-one-C-section-family-out ----
print("\n=== R2 leave-one-C-section-family-out ===", flush=True)
cs_fams = list(F2.loc[F2["mode"] == "C-section", "family"])
for drop in cs_fams:
    sub = F2[F2.family != drop]
    v2 = sub.loc[sub["mode"] == "Vaginal", "exc"].values
    c2 = sub.loc[sub["mode"] == "C-section", "exc"].values
    if len(c2) < 2: 
        print("  drop %-8s -> only %d C-section families left" % (drop, len(c2)), flush=True); continue
    print("  drop %-8s -> contrast %+.4f (C-section n=%d, median %+.4f)"
          % (drop, np.median(v2) - np.median(c2), len(c2), np.median(c2)), flush=True)

# ---- R3 technical confounds ----
print("\n=== R3 technical comparability ===", flush=True)
for col, lab in [("rich", "child richness"), ("dep", "child depth"),
                 ("msize", "maternal set size"), ("mdep", "maternal depth")]:
    a = F2.loc[F2["mode"] == "Vaginal", col]; b = F2.loc[F2["mode"] == "C-section", col]
    print("  %-20s vaginal %10.1f | C-section %10.1f | ratio %.2f"
          % (lab, a.median(), b.median(), (b.median()/a.median()) if a.median() else np.nan), flush=True)

# ---- R4 specificity: is it only OWN-mother sharing that drops? ----
print("\n=== R4 specificity ===", flush=True)
for m, g in F2.groupby("mode"):
    print("  %-10s own-mother %.4f | unrelated-mother %.4f" % (m, g.own.median(), g.unrel.median()), flush=True)
a = F2.loc[F2["mode"] == "Vaginal", "unrel"]; b = F2.loc[F2["mode"] == "C-section", "unrel"]
print("  unrelated-sharing vaginal vs C-section: %.4f vs %.4f (should be similar if kinship-specific)"
      % (a.median(), b.median()), flush=True)
F2.to_csv(os.path.join(W, "delivery_family_level.csv"), index=False)
