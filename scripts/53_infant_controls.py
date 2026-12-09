"""Infant bias toward rare vOTUs: ruling out three technical explanations.

C1 Depth: infants have higher depth → more rare ones detected. Recompute using a within-study depth-matched subset.
C2 Richness: samples with more carriage naturally include more rare ones. Recompute using carriage-count matching.
C3 Definitional circularity: adult prevalence is computed from adults, infants are not included — already the case, but need to confirm
   the direction is the same when treating the child group as an independent third party (the child group is also excluded from the adult prevalence calculation).
C4 Composition: is it just a compositional difference in crAss/temperate phages? Check by stratification.
"""
import sys, numpy as np, pandas as pd
from math import erfc, sqrt
OUT = sys.argv[1] if len(sys.argv)>1 else "."
A = pd.read_pickle(f"{OUT}/_A.pkl")
P = pd.read_csv(f"{OUT}/infant_sample_level.csv")
S = pd.read_pickle(f"{OUT}/_S.pkl")

def mwu(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); n1,n2=len(a),len(b)
    if n1<3 or n2<3: return np.nan,np.nan
    allv=np.concatenate([a,b]); rk=pd.Series(allv).rank().values
    U=rk[:n1].sum()-n1*(n1+1)/2
    _,c=np.unique(allv,return_counts=True); tie=((c**3-c).sum())
    den=(n1+n2)*(n1+n2-1); sd=np.sqrt(n1*n2/12*((n1+n2+1)-tie/den)) if den>0 else 0
    z=(U-n1*n2/2)/sd if sd>0 else 0.0
    return U/(n1*n2), erfc(abs(z)/sqrt(2))

P = P.merge(S[["sample_name","ldepth"]].rename(columns={"sample_name":"sample"}), on="sample", how="left")
print("C1 depth distribution (log10 bases)", flush=True)
for st, sub in P.groupby("study"):
    i=sub[sub.grp=="infant"]; a=sub[sub.grp=="adult"]
    print("  study %-5s infant %.2f | adult %.2f | diff %+.2f dex"
          % (st, i.ldepth.median(), a.ldepth.median(), i.ldepth.median()-a.ldepth.median()), flush=True)

print("\nC1' recompute after depth matching (match each infant to the 3 nearest adults by depth)", flush=True)
for st, sub in P.groupby("study"):
    i=sub[sub.grp=="infant"].dropna(subset=["ldepth"]); a=sub[sub.grp=="adult"].dropna(subset=["ldepth"])
    if len(i)<5 or len(a)<10: continue
    idx=set()
    for _,r in i.iterrows():
        d=(a.ldepth-r.ldepth).abs().nsmallest(3).index
        idx.update(d)
    am=a.loc[sorted(idx)]
    auc,p=mwu(i.med_prev.values, am.med_prev.values)
    print("  study %-5s AUC %.3f p=%.2g (matched adults n=%d, depth diff %+.2f dex)"
          % (st, auc, p, len(am), i.ldepth.median()-am.ldepth.median()), flush=True)

print("\nC2 recompute after carriage-count matching", flush=True)
for st, sub in P.groupby("study"):
    i=sub[sub.grp=="infant"]; a=sub[sub.grp=="adult"]
    if len(i)<5 or len(a)<10: continue
    idx=set()
    for _,r in i.iterrows():
        d=(a.n_total-r.n_total).abs().nsmallest(3).index
        idx.update(d)
    am=a.loc[sorted(idx)]
    auc,p=mwu(i.med_prev.values, am.med_prev.values)
    print("  study %-5s AUC %.3f p=%.2g (matched adults n=%d, median carriage infant %.0f vs adult %.0f)"
          % (st, auc, p, len(am), i.n_total.median(), am.n_total.median()), flush=True)

print("\nC3 child group as independent third party (also excluded from adult prevalence calculation)", flush=True)
rows=[]
for st, sub in A.groupby("study_id"):
    ch=sub[sub.grp=="child"]; adu=sub[sub.grp=="adult"]
    if ch.sample_name.nunique()<5 or adu.sample_name.nunique()<20: continue
    n_adu=adu.sample_name.nunique()
    prev=adu.groupby("genome").sample_name.nunique()/n_adu
    for s,d in ch.groupby("sample_name"):
        g=[x for x in d.genome.unique() if x in prev.index]
        if len(g)<5: continue
        rows.append(dict(study=st, med_prev=float(prev[g].median()), n_total=d.genome.nunique()))
C=pd.DataFrame(rows)
for st in C.study.unique() if len(C) else []:
    i=C[C.study==st]; a=P[(P.study==st)&(P.grp=="adult")]
    if len(i)<5 or len(a)<10: continue
    auc,p=mwu(i.med_prev.values, a.med_prev.values)
    print("  study %-5s child vs adult AUC %.3f p=%.2g (n_child=%d)" % (st,auc,p,len(i)), flush=True)

print("\nC4 is it just a compositional difference (recompute infant position stratified by lifestyle / crAss)", flush=True)
A2=A.copy(); A2["crass"]=A2.family_name.astype(str).str.contains("crassviridae",case=False,na=False)
for st, sub in A2.groupby("study_id"):
    inf=sub[sub.grp=="infant"]; adu=sub[sub.grp=="adult"]
    if inf.sample_name.nunique()<5 or adu.sample_name.nunique()<20: continue
    n_adu=adu.sample_name.nunique()
    for lab, mask in [("temperate", sub.lifestyle=="temperate"), ("lytic", sub.lifestyle=="lytic"),
                      ("non-crass", ~sub.crass)]:
        i2=inf[mask.reindex(inf.index, fill_value=False)]; a2=adu[mask.reindex(adu.index, fill_value=False)]
        if i2.sample_name.nunique()<5 or a2.sample_name.nunique()<10: continue
        prev=a2.groupby("genome").sample_name.nunique()/a2.sample_name.nunique()
        vi=[]; va=[]
        for s,d in i2.groupby("sample_name"):
            g=[x for x in d.genome.unique() if x in prev.index]
            if len(g)>=5: vi.append(float(prev[g].median()))
        cnt=a2.groupby("genome").sample_name.nunique(); na=a2.sample_name.nunique()
        for s,d in a2.groupby("sample_name"):
            own=set(d.genome.unique()); loo=cnt.copy()
            loo[loo.index.isin(own)]-=1; loo=loo/(na-1)
            g=[x for x in own if x in loo.index and loo[x]>0]
            if len(g)>=5: va.append(float(loo[g].median()))
        if len(vi)>=5 and len(va)>=10:
            auc,p=mwu(vi,va)
            print("  study %-5s %-10s AUC %.3f p=%.2g (n_inf=%d)" % (st,lab,auc,p,len(vi)), flush=True)
print("\nSAVED", flush=True)
