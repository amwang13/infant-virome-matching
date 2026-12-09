"""Harvest BioSample attributes for the mother-infant cohort.

Established already: instrument model and submission date are constant across all
286 runs, so a sequencing-batch explanation for the own-mother excess is excluded by
design — there is only one batch. What else is testable depends on what BioSample
carries; delivery mode appears as health_state 'birth-delivery-mode:<value>'.
Report coverage first: stratifying on a field that is mostly NA would be theatre.
"""
import sys, os, re, time
import urllib.request
import numpy as np, pandas as pd

W = sys.argv[1]
full = pd.read_csv(os.path.join(W, "full.tsv"), sep="\t")
full.columns = [c.strip() for c in full.columns]
ex = full.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
full["family"], full["role"], full["tp"] = ex[0], ex[1], ex[2]
full = full.dropna(subset=["family", "role"])
print("runs with family/role: %d | families %d" % (len(full), full.family.nunique()), flush=True)

cache = os.path.join(W, "biosample_attrs.tsv")
if os.path.exists(cache):
    A = pd.read_csv(cache, sep="\t")
    print("loaded cached attributes: %d rows" % len(A), flush=True)
else:
    rows = []
    accs = sorted(full.sample_accession.dropna().unique())
    for i, s in enumerate(accs):
        try:
            with urllib.request.urlopen(
                    f"https://www.ebi.ac.uk/ena/browser/api/xml/{s}", timeout=40) as f:
                xml = f.read().decode("utf-8", errors="replace")
        except Exception:
            continue
        d = {"sample_accession": s}
        for k, v in re.findall(r'<TAG>([^<]*)</TAG>\s*<VALUE>([^<]*)</VALUE>', xml):
            d[k.strip()] = v.strip()
        rows.append(d)
        if (i+1) % 50 == 0: print("  fetched %d/%d" % (i+1, len(accs)), flush=True)
        time.sleep(0.15)
    A = pd.DataFrame(rows)
    A.to_csv(cache, sep="\t", index=False)
    print("fetched attributes: %d rows, %d fields" % (len(A), A.shape[1]), flush=True)

F = full.merge(A, on="sample_accession", how="left")
print("\n=== attribute coverage ===", flush=True)
for col in [c for c in A.columns if c != "sample_accession"]:
    v = F[col].astype(str).str.strip()
    good = v[~v.isin(["nan", "NA", "", "not applicable", "missing"])]
    if len(good) == 0: continue
    nun = good.nunique()
    extra = ("| " + str(good.value_counts().head(4).to_dict())) if nun <= 8 else ""
    print("  %-26s %3d/%d non-missing | %d distinct %s"
          % (col, len(good), len(F), nun, extra), flush=True)

if "health_state" in F.columns:
    dm = F.health_state.astype(str).str.extract(r'birth-delivery-mode:\s*(.+)$')[0].str.strip()
    F["delivery"] = dm
    ok = dm[~dm.isin(["NA", "nan", ""])]
    print("\ndelivery mode informative: %d/%d runs | %s" % (len(ok), len(F), ok.value_counts().to_dict()), flush=True)
    if len(ok):
        fam = F[F.delivery.isin(ok.unique())]
        print("families with a delivery value: %d of %d" % (fam.family.nunique(), F.family.nunique()), flush=True)

F["lib_num"] = pd.to_numeric(F.library_name.astype(str).str.extract(r'(\d+)$')[0], errors="coerce")
print("\nlibrary_name numeric parsed: %d/%d" % (int(F.lib_num.notna().sum()), len(F)), flush=True)
if F.lib_num.notna().sum() > 100:
    F["lib_block"] = pd.qcut(F.lib_num.rank(method="first"), 4, labels=False)
    print("library-number quartile x role:\n%s" % pd.crosstab(F.lib_block, F.role).to_string(), flush=True)
    per_fam = F.groupby("family").lib_block.nunique()
    print("families spanning >1 library block: %d/%d" % (int((per_fam > 1).sum()), len(per_fam)), flush=True)
    print("  (if most families sit in ONE block, family and processing order are", flush=True)
    print("   confounded and a within-block permutation is the necessary control)", flush=True)
F.to_csv(os.path.join(W, "cohort_covariates.tsv"), sep="\t", index=False)
print("\nwrote cohort_covariates.tsv", flush=True)
