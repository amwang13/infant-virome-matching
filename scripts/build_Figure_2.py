import matplotlib as mpl, matplotlib.pyplot as plt
import numpy as np, pandas as pd, json

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 7.5,
    'axes.titlesize': 8,
    'axes.labelsize': 7.5,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

def apply_figure_style(sizes=(9, 8, 7.5)):
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': sizes[2],
        'axes.titlesize': sizes[1],
        'axes.labelsize': sizes[2],
        'xtick.labelsize': sizes[2],
        'ytick.labelsize': sizes[2],
        'legend.fontsize': sizes[2],
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

apply_figure_style(sizes=(9, 8, 7.5))

rs = np.random.RandomState(7)

TW = pd.read_csv("source_data/_all/twin_family_pairs.csv")
TD = pd.read_csv("source_data/_all/temporal_direction.csv")
SD = pd.read_csv("source_data/_all/snv_shared_depth.csv")
CM = pd.read_csv("source_data/_all/child_mother_matrix.csv")
TWA = json.load(open("source_data/_all/twin_stratum_auc.json"))

MC_raw = pd.read_csv("source_data/_all/mother_child_pairs.csv")
keep = set(CM.mother_family.unique())
MCf = MC_raw[MC_raw.other.isin(keep) & MC_raw.family.isin(keep)].copy()
MCf["frac"] = MCf.n_shared / MCf.n_kid.replace(0, np.nan)
MCf.to_csv("source_data/_all/timepoint_pairs_32.csv", index=False)

C_OWN="#1b6ca8"; C_UNR="#8a8a8a"; C_TWIN="#6a51a3"
ORD = ["Birth","14 days","1 month","2 months","3 months"]
fig = plt.figure(figsize=(7.09, 5.36))
gs = fig.add_gridspec(2, 3, hspace=0.80, wspace=0.52, left=0.105, right=0.985, top=0.875, bottom=0.115)

ax = fig.add_subplot(gs[0,0])
kid_n = MCf.drop_duplicates("run").n_kid.values
mom_n = MCf.drop_duplicates("other").n_mom.values
bins = np.logspace(0, np.log10(max(kid_n.max(), mom_n.max())*1.15), 26)
ax.hist(mom_n, bins=bins, color=C_UNR, alpha=.7, label="mothers")
ax.hist(kid_n, bins=bins, histtype="step", color=C_OWN, lw=1.5, label="children")
ax.set_xscale("log"); ax.set_xlabel("Number of detected vOTUs\nper viral profile"); ax.set_ylabel("Samples")
ax.set_title("Detected viral richness in pooled\nmaternal and individual child samples",
             fontsize=7.4, pad=4)
ax.legend(frameon=False, fontsize=7.0, loc="upper left", handlelength=1.0, borderpad=.1)
ax.text(-0.30,1.14,"a",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[0,1])
# All three prevalence classes under one eligibility rule. The earlier version used the
# primary rule of at least three detected viruses of that class per individual, under which
# no individual carries three common viruses, so the common class was absent from the panel
# the reviewer asked about. The relaxed rule of at least one is the only rule under which
# all three are evaluable; its AUCs match the relaxed rows of Table S5.
TWR = pd.read_csv("source_data/_all/twin_pairs_relaxed.csv")
_ST = ["rare", "uncommon", "common"]
for k, st in enumerate(_ST):
    for rel, col, off, sz, al in [("unrelated",C_UNR,-0.19,3.5,.22), ("twin",C_TWIN,0.19,11,.85)]:
        v = TWR[(TWR.stratum==st)&(TWR.rel==rel)].jac.values
        ax.scatter(k+off+rs.normal(0,.045,len(v)), v, s=sz, color=col, alpha=al, lw=0)
        ax.plot([k+off-.14,k+off+.14],[np.median(v)]*2, color=col, lw=1.6, solid_capstyle="butt")
    _t = TWR[(TWR.stratum==st)&(TWR.rel=="twin")].jac.values
    _u = TWR[(TWR.stratum==st)&(TWR.rel=="unrelated")].jac.values
    _a = float(np.mean([(1.0 if x>y else 0.5 if x==y else 0.0) for x in _t for y in _u]))
    ax.text(k, 1.30, "%.3f" % _a, ha="center", fontsize=7.0, color=C_TWIN)
    ax.text(k, 1.17, "%d vs %d" % (len(_t), len(_u)), ha="center", fontsize=6.3, color="#595959")
ax.text(0.01, 0.995, "AUC above, pairs below", transform=ax.transAxes,
        ha="left", va="top", fontsize=6.3, color="#595959")
ax.set_xticks(range(3))
ax.set_xticklabels(["rare\n(\u226410%)","uncommon\n(10\u201330%)","common\n(>30%)"], fontsize=6.8)
ax.set_ylabel("Jaccard sharing")
ax.set_title("Co-twins, independent cohort\n(\u22651 virus of the class per individual)", pad=4)
ax.set_ylim(-0.04, 1.48)
ax.text(0.03,0.56,"co-twin",color=C_TWIN,fontsize=7.2,transform=ax.transAxes)
ax.text(0.03,0.48,"unrelated",color=C_UNR,fontsize=7.2,transform=ax.transAxes)
ax.text(-0.30,1.14,"b",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[0,2])
bins = np.logspace(np.log10(max(0.8, SD.dep_min.min())), np.log10(SD.dep_min.max()*1.05), 30)
ax.hist(SD.dep_min, bins=bins, color=C_UNR, alpha=.8)
ax.axvline(10, color=C_OWN, lw=1.5)
ax.set_xscale("log")
ax.set_xlabel("Joint depth on a shared genome (×)"); ax.set_ylabel("Child–mother–genome triples")
ax.set_title("{:,} triples above 10× define\nthe 309 genomes compared".format(int((SD.dep_min>=10).sum())), pad=4)
ax.text(0.56,0.72,"10× cutoff",color=C_OWN,fontsize=7.0,transform=ax.transAxes)
ax.text(-0.30,1.14,"c",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[1,0])
for _, r in TD.iterrows(): ax.plot([0,1],[r.f_early,r.f_late],color=C_UNR,lw=.6,alpha=.5)
ax.scatter([0]*len(TD), TD.f_early, s=11, color=C_OWN, alpha=.8, lw=0, zorder=3)
ax.scatter([1]*len(TD), TD.f_late, s=11, color=C_UNR, alpha=.8, lw=0, zorder=3)
for x,v in [(0,TD.f_early.median()),(1,TD.f_late.median())]:
    ax.plot([x-.14,x+.14],[v]*2,color="#333",lw=1.7,zorder=4)
ax.set_xticks([0,1]); ax.set_xticklabels(["earlier\nmaternal","later\nmaternal"]); ax.set_xlim(-0.42,1.42)
ax.set_ylabel("Fraction of child's first\nvirome in that sample")
# the comparison did not establish a direction; the title names what was measured
ax.set_title("Sharing with earlier and later\nmaternal samples (%d of %d earlier-higher)" % ((TD.f_early>TD.f_late).sum(), len(TD)), pad=4)
ax.text(-0.34,1.14,"d",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[1,1])
lab = ["deposited","profiled","depth \u22653M",
     "paired families","in matching"]
val = [286, 284, 246, 131, 125]; famv = [44, 44, 44, 32, 32]
ax.barh(range(len(val))[::-1], val, 0.6, color=C_UNR, alpha=.75)
for i,(v,f) in enumerate(zip(val,famv)):
    ax.text(v+7, len(val)-1-i, "%d · %d fam" % (v,f), va="center", fontsize=6.9)
ax.set_yticks(range(len(val))[::-1]); ax.set_yticklabels(lab, fontsize=7.2)
ax.set_xlabel("Sequencing runs"); ax.set_xlim(0,395)
ax.set_title("Analysis set after filtering", pad=4)
ax.text(-0.44,1.14,"e",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[1,2])
# One table drives the panel, the test, the Results sentence and the caption. It uses the
# maternal representation of the headline sharing statistic -- each mother represented by
# her single deepest-coverage run -- which the earlier version of this panel did not: it
# pooled maternal timepoints, giving a birth median of +0.21 where the headline definition
# gives 0.00.
_RL = pd.read_csv("source_data/_all/age_excess_runlevel.csv")
_TS = json.load(open("source_data/_all/age_excess_test.json"))
_ORD = ["Birth", "14 days", "1 month", "2 months", "3 months"]
_ex = [_RL.loc[_RL.tp == t, "excess"].values for t in _ORD]
for k, v in enumerate(_ex):
    if not len(v):
        continue
    ax.boxplot([v], positions=[k], widths=0.46, showfliers=False, patch_artist=True, zorder=1,
               medianprops=dict(color=C_OWN, lw=1.5),
               boxprops=dict(facecolor="white", edgecolor=C_OWN, lw=.8),
               whiskerprops=dict(color=C_OWN, lw=.8), capprops=dict(color=C_OWN, lw=.8))
    ax.scatter(k + rs.normal(0, .055, len(v)), v, s=5.5, color=C_OWN, alpha=.55, lw=0, zorder=2)
ax.axhline(0, color=C_UNR, lw=.8, ls="--", zorder=0)
ax.set_xticks(range(5)); ax.set_xticklabels(["birth", "14 d", "1 mo", "2 mo", "3 mo"])
ax.set_xlim(-0.6, 4.6)
ax.set_ylabel("Own-mother excess sharing\n(own − mean unrelated)")
ax.set_title("Own-mother sharing excess by age", pad=4)
_lo = min(v.min() for v in _ex if len(v)); _hi = max(v.max() for v in _ex if len(v))
ax.set_ylim(_lo - 0.06, _hi + 0.18)
for k, t in enumerate(_ORD):
    g = _RL[_RL.tp == t]
    if len(g):
        # Only the sample count fits across five bins at this panel width; the family
        # count per bin is given in the caption.
        ax.text(k, _hi + 0.10, "%d" % len(g), ha="center",
                va="bottom", fontsize=6.5, color="#595959")
ax.text(-0.30, 1.14, "f", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

def _fit_tick_labels(fg, floor=5.6, step=0.4):
    """Shrink x tick labels only on the axes where neighbouring labels would touch.

    Enlarging the type for legibility makes categorical labels collide in the narrower
    panels. Rather than hand-tune each one, each axes is measured after layout and only
    the offending labels are reduced, down to a legibility floor.
    """
    fg.canvas.draw()
    for ax in fg.axes:
        labs = [t for t in ax.get_xticklabels() if t.get_text().strip()]
        if len(labs) < 2:
            continue
        size = labs[0].get_fontsize()
        while size > floor:
            r = fg.canvas.get_renderer()
            bb = sorted((t.get_window_extent(r) for t in labs), key=lambda b: b.x0)
            if all(bb[i].x1 <= bb[i + 1].x0 + 1.0 for i in range(len(bb) - 1)):
                break
            size -= step
            for t in labs:
                t.set_fontsize(size)
            fg.canvas.draw()

_fit_tick_labels(fig)
fig.savefig("figures/Figure_2.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_2.pdf", bbox_inches="tight")
