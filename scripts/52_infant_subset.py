"""What part of the adult pool does the infant virome belong to?

Q1 shows that 80% of infant vOTUs are shared with adults. If infants are merely randomly sampled from the adult pool (limited by depth/richness),
the shared batch should be the most prevalent batch among adults — falsifiable.
If infants are biased toward vOTUs that are rare among adults, that indicates active selection or a different source.

Control (placed first this time): comparison within study; adults use leave-one-out as self-control, to avoid self-contributed prevalence.
"""
import sys, numpy as np, pandas as pd
from math import erfc, sqrt
OUT = sys.argv[1] if len(sys.argv)>1 else "."
A = pd.read_pickle(f"{OUT}/_A.pkl")

def mwu(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); n1,n2=len(a),len(b)
    if n1<3 or n2<3: return np.nan,np.nan
    allv=np.concatenate([a,b]); rk=pd.Series(allv).rank().values
    U=rk[:n1].sum()-n1*(n1+1)/2
    _,c=np.unique(allv,return_counts=True); tie=((c**3-c).sum())
    den=(n1+n2)*(n1+n2-1); sd=np.sqrt(n1*n2/12*((n1+n2+1)-tie/den)) if den>0 else 0
    z=(U-n1*n2/2)/sd if sd>0 else 0.0
    return U/(n1*n2), erfc(abs(z)/sqrt(2))

rows=[]
for st, sub in A.groupby("study_id"):
    inf = sub[sub.grp=="infant"]; adu = sub[sub.grp=="adult"]
    if inf.sample_name.nunique()<5 or adu.sample_name.nunique()<20: continue
    n_adu = adu.sample_name.nunique()
    prev = adu.groupby("genome").sample_name.nunique()/n_adu
    for s, d in inf.groupby("sample_name"):
        g=[x for x in d.genome.unique() if x in prev.index]
        if len(g)<5: continue
        rows.append(dict(study=st, sample=s, n_shared=len(g), n_total=d.genome.nunique(),
                         med_prev=float(prev[g].median()), grp="infant"))
    cnt = adu.groupby("genome").sample_name.nunique()
    for s, d in adu.groupby("sample_name"):
        own = set(d.genome.unique())
        loo = cnt.copy()
        loo[loo.index.isin(own)] -= 1          # Leave-one-out: remove self contribution
        loo = loo/(n_adu-1)
        g=[x for x in own if x in loo.index and loo[x]>0]
        if len(g)<5: continue
        rows.append(dict(study=st, sample=s, n_shared=len(g), n_total=len(own),
                         med_prev=float(loo[g].median()), grp="adult"))
P=pd.DataFrame(rows)
print("Comparable samples %d (%s)" % (len(P), dict(P.grp.value_counts())), flush=True)

print("\nWithin each study: median prevalence among adults of carried vOTUs", flush=True)
out=[]
for st, sub in P.groupby("study"):
    i=sub[sub.grp=="infant"]; a=sub[sub.grp=="adult"]
    if len(i)<5 or len(a)<10: continue
    auc,p=mwu(i.med_prev.values, a.med_prev.values)
    out.append(dict(study=st,n_inf=len(i),n_adu=len(a),
                    inf_med=i.med_prev.median(), adu_med=a.med_prev.median(), auc=auc, p=p))
    print("  study %-5s infant %.3f (n=%d) | adult %.3f (n=%d) | AUC %.3f p=%.2g"
          % (st, i.med_prev.median(), len(i), a.med_prev.median(), len(a), auc, p), flush=True)
    print("            Median carried count: infant %.0f | adult %.0f"
          % (i.n_total.median(), a.n_total.median()), flush=True)
O=pd.DataFrame(out)
if len(O):
    O.to_csv(f"{OUT}/infant_prevalence_position.csv", index=False)
    print("\n  AUC>0.5 = infants biased toward vOTUs more prevalent among adults (sampling)", flush=True)
    print("  AUC<0.5 = infants biased toward vOTUs rare among adults (selection/different source)", flush=True)
P.to_csv(f"{OUT}/infant_sample_level.csv", index=False)
print("\nSAVED", flush=True)
