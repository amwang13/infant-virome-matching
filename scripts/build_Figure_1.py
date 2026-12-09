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

H = pd.read_csv("source_data/_all/hook_ranks.csv")
HS = json.load(open("source_data/_all/hook_strict.json"))
SP = pd.read_csv("source_data/_all/stratum_pairs.csv")
SE = pd.read_csv("source_data/_all/stratum_excess.csv").set_index("stratum")
TWA = json.load(open('source_data/_all/twin_stratum_auc.json'))

C_OWN="#1b6ca8"; C_UNR="#8a8a8a"; C_ACC="#b8500f"
STR=["rare","uncommon","common"]; LBL={"rare":"rare\n(≤10%)","uncommon":"uncommon\n(10–30%)","common":"common\n(>30%)"}

_TWx = pd.read_csv("source_data/_all/twin_family_pairs.csv")
r_med_tw = float(_TWx[(_TWx.stratum=="rare")&(_TWx.rel=="twin")].jac.median())
u_med_tw = float(_TWx[(_TWx.stratum=="uncommon")&(_TWx.rel=="twin")].jac.median())
_TWR = pd.read_csv("source_data/_all/twin_pairs_relaxed.csv")
fig = plt.figure(figsize=(7.09, 7.30))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.55,
                      left=0.095, right=0.985, top=0.895, bottom=0.085)

ax = fig.add_subplot(gs[0,0])
ax.scatter(H.best_other, H.own, s=11, color=C_OWN, alpha=.65, lw=0)
lim=[0, max(H.own.max(), H.best_other.max())*1.06]
ax.plot(lim, lim, color=C_UNR, lw=.8, ls="--", zorder=0); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Best unrelated mother (Jaccard)"); ax.set_ylabel("Own mother (Jaccard)")
ax.set_title("Own mother is the top match\nfor most child samples", pad=4)
ax.text(.04,.94,"%d of %d above the line" % (HS["n_rank1"], HS["n_child"]),
        transform=ax.transAxes, fontsize=7.2, color=C_OWN, va="top")
ax.text(.88,.80,"equal", transform=ax.transAxes, fontsize=6.8, color=C_UNR,
        ha="center", va="top")
ax.text(-0.32,1.11,"a",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[0,1])
ax.hist(H["rank"], bins=np.arange(0.5,33.5,1), color=C_OWN, lw=0)
ax.axhline(len(H)/32, color=C_UNR, lw=.9, ls="--")
ax.set_xlabel("Rank of true mother (of 32)"); ax.set_ylabel("Child samples")
ax.set_title("Rank 1 for 54% of samples,\nlast for 18%", pad=4)
ax.text(.40,.93,"chance", transform=ax.transAxes, fontsize=6.8, color=C_UNR)
ax.text(.40,.76,"median rank 1\n(17 when permuted)", transform=ax.transAxes,
        fontsize=7.2, color=C_OWN, va="top")
ax.set_xlim(0,33)
ax.text(-0.32,1.11,"b",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[0,2])
ks=[1,3,5]; obs=[HS["topk"][str(k)]["observed"] for k in ks]
nm=[HS["topk"][str(k)]["null_median"] for k in ks]
lo=[HS["topk"][str(k)]["null_lo"] for k in ks]; hi=[HS["topk"][str(k)]["null_hi"] for k in ks]
x=np.arange(3)
ax.bar(x-0.19, obs, .36, color=C_OWN, label="observed")
ax.bar(x+0.19, nm, .36, color=C_UNR, label="permuted mothers")
ax.errorbar(x+0.19, nm, yerr=[np.array(nm)-np.array(lo), np.array(hi)-np.array(nm)],
            fmt="none", ecolor="#4a4a4a", elinewidth=.8, capsize=1.6)
ax.set_xticks(x); ax.set_xticklabels(["top-1","top-3","top-5"])
ax.set_ylabel("Fraction of child samples")
ax.set_title("Top-1: +51 points above\npermuted labels", pad=4)
ax.legend(frameon=False, fontsize=7.0, loc="upper left", handlelength=1.1, borderpad=0.1)
ax.set_ylim(0,1)
ax.text(-0.32,1.11,"c",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[1,:2])
rs=np.random.RandomState(7); pos=0; xt=[]; xl=[]
for s in STR:
    g=SP[SP.stratum==s]
    for rel,col,off in [("unrelated",C_UNR,-0.17),("own",C_OWN,0.17)]:
        v=g.loc[g.rel==rel,"frac"].values
        # boxes summarise, points keep the zeros and the small groups visible
        bp=ax.boxplot([v], positions=[pos+off], widths=0.26, showfliers=False,
                      patch_artist=True, zorder=1,
                      medianprops=dict(color=col, lw=1.4),
                      boxprops=dict(facecolor="white", edgecolor=col, lw=.8, alpha=.95),
                      whiskerprops=dict(color=col, lw=.8), capprops=dict(color=col, lw=.8))
        ax.scatter(pos+off+rs.normal(0,.045,len(v)), v, s=3.2, color=col, alpha=.28, lw=0, zorder=2)
    xt.append(pos); xl.append(LBL[s]); pos+=1
ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_xlim(-0.55, len(STR)-0.45)
ax.set_ylabel("Fraction of the child's viruses\nfound in that mother")
ax.set_title("Excess is largest for uncommon viruses;\nunrelated-pair sharing is lowest for rare ones", pad=5)
for i,s in enumerate(STR):
    u=SP[(SP.stratum==s)&(SP.rel=="unrelated")].frac
    ax.text(i-0.17,-0.085,"%.0f%% zero" % (100*(u==0).mean()), fontsize=6.5, color=C_UNR, ha="center")
    ax.text(i+0.17,1.05,"%+.2f" % SE.observed[s], fontsize=7.0, color=C_OWN, ha="center")
ax.set_ylim(-0.12,1.13)
ax.text(.985,.56,"own mother", transform=ax.transAxes, fontsize=7.2, color=C_OWN, ha="right")
ax.text(.985,.45,"unrelated", transform=ax.transAxes, fontsize=7.2, color=C_UNR, ha="right")
ax.text(-0.125,1.07,"d",transform=ax.transAxes,fontsize=10.0,fontweight="bold")


ax = fig.add_subplot(gs[1,2])
st=["rare","uncommon","common"]
_T5 = pd.read_csv("tables/tableS6_twin_all_strata.csv")
_T5 = _T5[_T5.eligibility.str.startswith("relaxed")].set_index("stratum")
_AU = [float(_T5.loc[s_, "auc"]) for s_ in ("rare", "uncommon", "common")]
_NP = [int(_T5.loc[s_, "co_twin_pairs"]) for s_ in ("rare", "uncommon", "common")]
ax.plot(range(3), _AU, "o-", color=C_ACC, ms=4.5, lw=1.4)
ax.set_ylim(0.5,1.06); ax.set_xlim(-0.35,2.35)
ax.set_xticks(range(3)); ax.set_xticklabels(["rare","uncommon","common"])
ax.axhline(0.5, color=C_UNR, lw=.8, ls="--")
ax.set_ylim(0.44, 1.10)
ax.set_ylabel("Twin vs unrelated\ndiscriminability (AUC)")
ax.set_title("Twins: discriminability falls\nas prevalence rises (\u22651 virus rule)", pad=4)
for i,s in enumerate(st):
    ax.text(0.97, 0.97, "\n".join("%-9s %.3f (n=%d)" % (l, a, n)
                             for l, a, n in zip(("rare", "uncommon", "common"), _AU, _NP)),
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9, color=C_ACC,
        linespacing=1.5, family="monospace")
_TMED = {st: float(_TWR[(_TWR.stratum == st) & (_TWR.rel == "twin")].jac.median())
         for st in ["rare", "uncommon", "common"]}
ax.text(.30, .14, "raw median sharing: rare %.3f,\nuncommon %.3f, common %.3f"
        % (_TMED["rare"], _TMED["uncommon"], _TMED["common"]),
        transform=ax.transAxes, fontsize=6.8, color=C_UNR, ha="left")
ax.text(-0.36,1.11,"e",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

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
fig.savefig("figures/Figure_1.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_1.pdf", bbox_inches="tight")
