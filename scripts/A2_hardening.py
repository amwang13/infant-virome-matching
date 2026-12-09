"""Three hardening tests for Q3 (own-mother excess sharing).

Codex's concern: "mother" may proxy household, delivery mode, feeding, or batch.
Sequencing batch is already excluded by design (one instrument, one submission date).
What this script adds:

H-A  Delivery-mode stratification. Vaginal delivery transfers maternal microbiota;
     C-section largely bypasses it. If the own-mother excess is transmission, it
     should be larger in vaginally delivered infants. If it is shared household, the
     two should look alike. 43/44 families carry a value (137 vaginal / 25 C-section
     runs). This is the closest thing to a mechanistic contrast available here.
     NOTE: this is a difference-in-differences on 43 families and is underpowered;
     report the direction and interval, not a verdict.

H-B  Within-library-block permutation. Library numbers order processing; 26/44
     families span more than one block, so permuting mother labels WITHIN block
     preserves any processing-order structure while destroying kinship.

H-C  Child-sex control. Sex is recorded and cannot plausibly mediate maternal
     transmission, so an own-mother excess that differs by child sex would indicate
     residual structure rather than biology. Used as a negative control.

All inference is per child (one row), never per pair.
"""
import sys, os, glob
import numpy as np, pandas as pd
from math import erfc, sqrt

W = sys.argv[1]
PROF = os.path.join(W, "prof")
MIN_READS, BREADTH = 3_000_000, 0.50
rs = np.random.RandomState(20260811)

F = pd.read_csv(os.path.join(W, "cohort_covariates.tsv"), sep="\t")
F["read_count"] = pd.to_numeric(F.get("read_count"), errors="coerce")
if F.read_count.isna().all():
    mi = pd.read_csv(os.path.join(W, "mi.tsv"), sep="\t")
    F = F.merge(mi[["run_accession", "read_count"]], on="run_accession",
                how="left", suffixes=("_x", ""))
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
kids = [(r.run_accession, r.family) for _, r in kid.iterrows()
        if len(det[r.run_accession]) >= 5 and r.family in one]
print("mothers %d | child runs %d | families %d"
      % (len(one), len(kids), len({f for _, f in kids})), flush=True)

def excess(assign, subset=None):
    out = []
    for run, fam in kids:
        if subset is not None and run not in subset: continue
        kset = det[run]
        own = len(kset & one[assign[fam]])/len(kset)
        un = [len(kset & one[f])/len(kset) for f in one if f != assign[fam]]
        out.append((run, fam, own - float(np.mean(un))))
    return pd.DataFrame(out, columns=["run", "family", "exc"])

ident = {f: f for f in one}
E = excess(ident)
print("overall per-child excess: median %+.4f | %d/%d positive"
      % (E.exc.median(), int((E.exc > 0).sum()), len(E)), flush=True)

# ---------------- H-A delivery mode ----------------
dm = F[F.role == "Child"].drop_duplicates("run_accession").set_index("run_accession").delivery.to_dict()
dm_fam = F.dropna(subset=["delivery"])
dm_fam = dm_fam[dm_fam.delivery.isin(["Vaginal", "C-section"])]
fam_mode = dm_fam.groupby("family").delivery.agg(lambda v: v.mode().iloc[0]).to_dict()
E["mode"] = E.family.map(fam_mode)
print("\n=== H-A delivery mode ===", flush=True)
print("children by mode: %s" % E["mode"].value_counts(dropna=False).to_dict(), flush=True)
for m, g in E.dropna(subset=["mode"]).groupby("mode"):
    print("  %-10s n=%2d children (%d families) | median excess %+.4f | %d/%d positive"
          % (m, len(g), g.family.nunique(), g.exc.median(), int((g.exc > 0).sum()), len(g)), flush=True)
va = E.loc[E["mode"] == "Vaginal", "exc"].values
cs = E.loc[E["mode"] == "C-section", "exc"].values
if len(va) >= 5 and len(cs) >= 5:
    obs = float(np.median(va) - np.median(cs))
    pool = np.concatenate([va, cs]); null = []
    for _ in range(5000):
        p = rs.permutation(pool)
        null.append(float(np.median(p[:len(va)]) - np.median(p[len(va):])))
    null = np.array(null)
    print("  vaginal - C-section = %+.4f | label-permutation null %+.4f [%.4f, %.4f] | p=%.4f"
          % (obs, np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5),
             (1 + (null >= obs).sum())/(len(null)+1)), flush=True)
    print("  transmission predicts vaginal > C-section; shared household predicts no difference", flush=True)
else:
    print("  too few C-section children for a contrast (n=%d)" % len(cs), flush=True)

# ---------------- H-B within-library-block permutation ----------------
print("\n=== H-B within-library-block permutation ===", flush=True)
blk = F[F.role == "Mother"].groupby("family").lib_block.agg(lambda v: v.mode().iloc[0]).to_dict()
groups = {}
for f, b in blk.items(): groups.setdefault(b, []).append(f)
print("mothers per library block: %s" % {k: len(v) for k, v in sorted(groups.items())}, flush=True)
obs = float(E.exc.median())
null = []
for _ in range(2000):
    perm = {}
    for b, fs in groups.items():
        perm.update(dict(zip(sorted(fs), rs.permutation(sorted(fs)))))
    for f in one:
        perm.setdefault(f, f)
    null.append(float(excess(perm).exc.median()))
null = np.array(null)
print("  observed %+.4f | within-block null %+.4f [%.4f, %.4f] | p=%.4f"
      % (obs, np.median(null), np.percentile(null, 2.5), np.percentile(null, 97.5),
         (1 + (null >= obs).sum())/(len(null)+1)), flush=True)

# ---------------- H-C child sex negative control ----------------
print("\n=== H-C child sex (negative control) ===", flush=True)
sx = F[F.role == "Child"].drop_duplicates("run_accession").set_index("run_accession").sex.to_dict()
E["sex"] = E.run.map(sx)
for s, g in E.dropna(subset=["sex"]).groupby("sex"):
    print("  %-8s n=%2d | median excess %+.4f" % (s, len(g), g.exc.median()), flush=True)
m_ = E.loc[E.sex == "male", "exc"].values; f_ = E.loc[E.sex == "female", "exc"].values
if len(m_) >= 5 and len(f_) >= 5:
    obs = float(np.median(m_) - np.median(f_))
    pool = np.concatenate([m_, f_]); null = []
    for _ in range(5000):
        p = rs.permutation(pool)
        null.append(float(np.median(p[:len(m_)]) - np.median(p[len(m_):])))
    null = np.array(null)
    pv = (1 + np.sum(np.abs(null) >= abs(obs)))/(len(null)+1)
    print("  male - female = %+.4f | two-sided p=%.4f %s"
          % (obs, pv, "(flat, as expected)" if pv > 0.05 else "(NOT flat - residual structure)"), flush=True)
E.to_csv(os.path.join(W, "hardening_per_child.csv"), index=False)
print("\nwrote hardening_per_child.csv", flush=True)
