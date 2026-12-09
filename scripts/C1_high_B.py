"""Raise permutation counts so P values are not pinned at the resolution floor,
and move the rarefaction correction to the child level.

Reviewer points addressed:
  7.5  Primary claims used B = 500 and every P landed at 1/(B+1). Rerun higher.
  7.7  The rarefaction correction was computed per sample (+0.110 -> +0.063) while the
       primary estimand is the child-level +0.156. Redo it at the child level so the
       reported attenuation refers to the same quantity as the headline.

Usage:  C1_high_B.py q1
        C1_high_B.py q3 <prof_dir> <mi.tsv>
Writes q1_highB.json / q3_highB.json.
"""
import sys, os, glob, json
import numpy as np, pandas as pd

MODE = sys.argv[1]
rs = np.random.RandomState(20260812)

def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3: return np.nan
    rk = pd.Series(np.concatenate([a, b])).rank().values
    return (rk[:n1].sum() - n1*(n1+1)/2)/(n1*n2)

if MODE == "q1":
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    A = pd.read_pickle("_A.pkl")
    out = {}
    for st, sub in A.groupby("study_id"):
        if sub[sub.grp == "infant"].sample_name.nunique() < 5: continue
        if sub[sub.grp == "adult"].sample_name.nunique() < 40: continue
        names = sorted(sub.sample_name.unique()); votus = sorted(sub.genome.unique())
        ni = {s: i for i, s in enumerate(names)}; nv = {g: i for i, g in enumerate(votus)}
        X = np.zeros((len(names), len(votus)), bool)
        X[sub.sample_name.map(ni).values, sub.genome.map(nv).values] = True
        meta = (sub.groupby("sample_name")
                   .agg(rich=("genome", "nunique"), dep=("ldepth", "first"), grp=("grp", "first"))
                   .reindex(names).reset_index())
        meta["lr"] = np.log10(meta["rich"])
        inf_i = np.array([ni[s] for s in meta.loc[meta.grp == "infant", "sample_name"]])
        adu_i = np.array([ni[s] for s in meta.loc[(meta.grp == "adult") & meta.dep.notna(), "sample_name"]])
        if len(inf_i) < 5 or len(adu_i) < 40: continue
        lr, dp = meta.lr.values, meta.dep.values
        Z = np.column_stack([(lr - lr[adu_i].mean())/lr[adu_i].std(),
                             (dp - dp[adu_i].mean())/dp[adu_i].std()])
        Za = Z[adu_i]

        def score(focal, ref, inclusion):
            n_ref = len(ref); cnt = X[ref].sum(0).astype(float)
            refset = set(int(x) for x in ref); res = []
            for s in focal:
                s = int(s); own = np.flatnonzero(X[s])
                if own.size == 0: continue
                inref = s in refset
                p = (cnt[own] - (1.0 if inref else 0.0))/max((n_ref-1) if inref else n_ref, 1)
                keep = p[p > 0] if inclusion == "drop_single" else p
                if keep.size >= 5: res.append(float(np.median(keep)))
            return np.array(res)

        def score_ref(ref, inclusion):
            n_ref = len(ref); cnt = X[ref].sum(0).astype(float); res = []
            for s in ref:
                own = np.flatnonzero(X[int(s)])
                if own.size == 0: continue
                p = (cnt[own] - 1.0)/(n_ref - 1)
                keep = p[p > 0] if inclusion == "drop_single" else p
                if keep.size >= 5: res.append(float(np.median(keep)))
            return np.array(res)

        for inclusion in ["keep_all", "drop_single"]:
            obs = auc(score(inf_i, adu_i, inclusion), score_ref(adu_i, inclusion))
            null = []
            for b in range(B):
                free = np.ones(len(adu_i), bool); picks = []
                for i in rs.permutation(len(inf_i)):
                    d = np.where(free, ((Za - Z[inf_i[i]])**2).sum(1), np.inf)
                    j = int(np.argmin(d)); free[j] = False; picks.append(adu_i[j])
                ps = np.array(picks); rest = np.setdiff1d(adu_i, ps)
                if len(rest) < 20: continue
                v = auc(score(ps, rest, inclusion), score_ref(rest, inclusion))
                if v == v: null.append(v)
                if (b+1) % 500 == 0:
                    print("  study %s %s: %d/%d" % (st, inclusion, b+1, B), flush=True)
            null = np.array(null)
            k = "study%d_%s" % (int(st), inclusion)
            out[k] = dict(observed=float(obs), null_median=float(np.median(null)),
                          null_lo=float(np.percentile(null, 2.5)),
                          null_hi=float(np.percentile(null, 97.5)),
                          p=float((1 + (null <= obs).sum())/(len(null)+1)),
                          B=int(len(null)), n_unique=int(len(np.unique(np.round(null, 6)))))
            json.dump(out, open("q1_highB.json", "w"), indent=1)
            print("  -> %s obs %.4f null %.4f p %.5f (B=%d uniq %d)"
                  % (k, obs, np.median(null), out[k]["p"], out[k]["B"], out[k]["n_unique"]), flush=True)
    print("\nwrote q1_highB.json", flush=True)

if MODE == "q3":
    PROF, META = sys.argv[2], sys.argv[3]
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
    MIN_READS, BREADTH = 3_000_000, 0.50
    M = pd.read_csv(META, sep="\t")
    ex = M.sample_title.astype(str).str.extract(r'^([^-]+)-(Mother|Child):(.+)$')
    M["family"], M["role"] = ex[0], ex[1]
    M = M.dropna(subset=["family", "role"])
    M["read_count"] = pd.to_numeric(M.read_count, errors="coerce")
    M = M[M.read_count >= MIN_READS]
    det = {}
    for f in sorted(glob.glob(os.path.join(PROF, "*.virus.tsv.gz"))):
        run = os.path.basename(f).split(".")[0]
        try: d = pd.read_csv(f, sep="\t")
        except Exception: continue
        cf = [c for c in d.columns if "covered fraction" in c.lower()]
        if cf: det[run] = set(d.loc[d[cf[0]] >= BREADTH, d.columns[0]].astype(str))
    M = M[M.run_accession.isin(det)]
    mom, kid = M[M.role == "Mother"], M[M.role == "Child"]
    one = {f: det[g.sort_values("read_count", ascending=False).run_accession.iloc[0]]
           for f, g in mom.groupby("family")}
    kids = [(r.run_accession, r.family) for _, r in kid.iterrows()
            if len(det[r.run_accession]) >= 5 and r.family in one]

    def child_excess(assign, src=None):
        src = src if src is not None else one
        rec = {}
        for run, fam in kids:
            k = det[run]
            own = len(k & src[assign[fam]])/len(k)
            un = np.mean([len(k & src[f])/len(k) for f in src if f != assign[fam]])
            rec.setdefault(fam, []).append(own - un)
        pc = {f: float(np.median(v)) for f, v in rec.items()}
        return float(np.median(list(pc.values()))), pc

    ident = {f: f for f in one}
    obs, pc = child_excess(ident)
    print("child-level excess %.4f | %d children | %d positive"
          % (obs, len(pc), sum(1 for v in pc.values() if v > 0)), flush=True)
    fams = sorted(one)
    null = []
    for b in range(B):
        v, _ = child_excess(dict(zip(fams, rs.permutation(fams))))
        null.append(v)
        if (b+1) % 2000 == 0: print("  perm %d/%d" % (b+1, B), flush=True)
    null = np.array(null)
    res = dict(observed=obs, n_children=len(pc),
               n_positive=int(sum(1 for v in pc.values() if v > 0)),
               null_median=float(np.median(null)),
               null_lo=float(np.percentile(null, 2.5)), null_hi=float(np.percentile(null, 97.5)),
               p=float((1 + (null >= obs).sum())/(len(null)+1)), B=int(len(null)),
               n_unique=int(len(np.unique(np.round(null, 6)))))
    print("  perm p=%.6f (B=%d uniq %d)" % (res["p"], res["B"], res["n_unique"]), flush=True)
    nmin = min(len(s) for s in one.values())
    print("\nchild-level rarefaction to %d vOTUs per mother, 500 draws" % nmin, flush=True)
    draws = []
    for _ in range(500):
        rar = {f: set(rs.choice(sorted(s), nmin, replace=False)) for f, s in one.items()}
        v, _ = child_excess(ident, src=rar)
        draws.append(v)
    draws = np.array(draws)
    res.update(rarefied_child_median=float(np.median(draws)),
               rarefied_child_lo=float(np.percentile(draws, 2.5)),
               rarefied_child_hi=float(np.percentile(draws, 97.5)), rarefy_n=int(nmin))
    print("  rarefied child-level %.4f [%.4f, %.4f] vs unrarefied %.4f"
          % (res["rarefied_child_median"], res["rarefied_child_lo"],
             res["rarefied_child_hi"], obs), flush=True)
    json.dump(res, open("q3_highB.json", "w"), indent=1)
    print("\nwrote q3_highB.json", flush=True)
