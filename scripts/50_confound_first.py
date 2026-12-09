# Cluster paths and scheduler accounts are parameterised: set $WORK, $PROJECT and
# $CONDA_ROOT for your site, and replace the YOUR_* scheduler fields, before running.
"""First check the confounding structure, then decide what can be asked.

Three candidate dimensions: lifestyle (industrialized/hunter-gatherer), age, disease.
For each dimension, first answer:
  (a) Is it nested within study? (If fully nested, any effect cannot be separated from batch)
  (b) Is it correlated with sequencing depth? (Depth-driven detection is a known strong confounder)
  (c) How large is its sample size after removing nesting?
Only dimensions that pass these three checks are worth pursuing further.
"""
import sys, io, subprocess
import numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv)>1 else "."
Z = "$WORK/db/uhgv_zenodo"

def zread(p, **kw):
    r = subprocess.run(["zstd","-dc",p], capture_output=True)
    return pd.read_csv(io.BytesIO(r.stdout), sep="\t", **kw)

sm = zread(f"{Z}/read_mapping_sample_metadata.tsv.zst", low_memory=False)
sm.columns=[c.strip() for c in sm.columns]
bs = zread(f"{Z}/source_biosample_metadata.tsv.zst", low_memory=False)
bs.columns=[c.strip() for c in bs.columns]
print("sample %d | biosample %d" % (len(sm), len(bs)), flush=True)

# Merge disease
key = "biosample_id" if "biosample_id" in sm.columns else None
if key and "sample_accession" in bs.columns:
    sm = sm.merge(bs[["sample_accession","disease","host_body_site","age"]].rename(
        columns={"sample_accession":key,"age":"age_bs"}), on=key, how="left")
print("Column after merge: disease Not empty %d" % sm.disease.notna().sum() if "disease" in sm.columns else "None disease", flush=True)

sm["depth"] = pd.to_numeric(sm.total_bases, errors="coerce")
sm["ldepth"] = np.log10(sm.depth.replace(0,np.nan))

def check(dimname, series, min_n=100):
    print("\n" + "="*62, flush=True)
    print("Dimension: %s" % dimname, flush=True)
    print("="*62, flush=True)
    d = pd.DataFrame({"v":series, "study":sm.study_id, "ldepth":sm.ldepth}).dropna(subset=["v"])
    d = d[d.v.astype(str).str.upper().ne("NULL")]
    vc = d.v.value_counts()
    print("  Get value: %s" % dict(vc.head(6)), flush=True)
    if len(vc) < 2 or vc.iloc[1] < 20:
        print("  → Category too few or too small, abandoning", flush=True); return None
    # (a) Nesting test: how many distinct values does each study contain
    per = d.groupby("study").v.nunique()
    mixed = per[per>1]
    n_mixed_samples = d[d.study.isin(mixed.index)].shape[0]
    print("  (a) %d/%d Each study internally contains multiple values; these studies cover %d sample (%.0f%%)"
          % (len(mixed), len(per), n_mixed_samples, 100*n_mixed_samples/len(d)), flush=True)
    if len(mixed)==0:
        print("      → Fully nested within study; effect is confounded with batch. Discard.。", flush=True); return None
    # (b) Depth confounding
    g = d.dropna(subset=["ldepth"]).groupby("v").ldepth.median()
    print("  (b) Median of log10 depth per group: %s" % {k: round(v,2) for k,v in g.items()}, flush=True)
    print("      Range %.2f dex (%.1f×)" % (g.max()-g.min(), 10**(g.max()-g.min())), flush=True)
    # (c) Comparable sample size within study
    ok = d[d.study.isin(mixed.index)]
    print("  (c) study Internally comparable: %d sample, %d a study" % (len(ok), ok.study.nunique()), flush=True)
    print("      Distribution: %s" % dict(ok.v.value_counts().head(5)), flush=True)
    return ok

res = {}
res["lifestyle"] = check("lifestyle (industrialized/hunter-gatherer)", sm["lifestyle"] if "lifestyle" in sm.columns else pd.Series(dtype=object))
if "disease" in sm.columns:
    res["disease"] = check("disease", sm["disease"])
age = pd.to_numeric(sm.age, errors="coerce")
res["age"] = check("age grouping (infant/toddler <3 / child / adult)",
                   pd.cut(age, [-0.1,3,18,120], labels=["infant","child","adult"]).astype(object))
if "country" in sm.columns:
    res["country"] = check("country", sm["country"])

sm.to_pickle(f"{OUT}/_sm.pkl")
print("\nSAVED", flush=True)
