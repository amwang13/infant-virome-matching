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


AP = pd.read_csv("source_data/_all/strain_polymorphic.csv")
A_all = pd.read_csv("source_data/_all/strain_agreement.csv")
P = json.load(open("source_data/_all/strain_poly_summary.json"))

# per-child paired table
per = []
for r, d in AP.groupby("run"):
    kf = d.family.iloc[0]
    ow = d[d.mother_family == kf].agreement; un = d[d.mother_family != kf].agreement
    if len(ow) and len(un):
        per.append(dict(run=r, family=kf, own=ow.median(), unrelated=un.median(),
                        delta=ow.median()-un.median(), n_own=len(ow), n_unrel=len(un),
                        dep=d.dep_min.median(), npos=d.n_pos.median()))
PCP = pd.DataFrame(per)

C_OWN="#1b6ca8"; C_UNR="#8a8a8a"
fig = plt.figure(figsize=(7.09, 5.24))
gs = fig.add_gridspec(2, 3, hspace=1.05, wspace=0.58, left=0.095, right=0.985, top=0.885, bottom=0.115)

# a: distributions on polymorphic sites
ax = fig.add_subplot(gs[0,0])
w=0.35
allo = A_all[A_all.rel=="own"].agreement.median(); allu = A_all[A_all.rel=="unrelated"].agreement.median()
ax.bar([0-w/2, 1-w/2], [allo, P["own_median"]], w, color=C_OWN, label="own")
ax.bar([0+w/2, 1+w/2], [allu, P["unrelated_median"]], w, color=C_UNR, label="unrelated")
for x,v in [(0-w/2,allo),(0+w/2,allu),(1-w/2,P["own_median"]),(1+w/2,P["unrelated_median"])]:
    ax.text(x, v+0.012, "%.2f" % v, ha="center", fontsize=7.0)
ax.set_xticks([0,1]); ax.set_xticklabels(["all called\npositions","variable\npositions only"])
ax.set_ylabel("Median agreement"); ax.set_ylim(0,1.16)
ax.set_title("Median consensus agreement at all\nand at variable positions", pad=4)
ax.set_ylim(0, 1.30)
ax.legend(frameon=False, fontsize=7.0, loc="upper center", handlelength=1.0,
          borderpad=.1, ncol=2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.02))
ax.text(-0.30,1.13,"a",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

ax = fig.add_subplot(gs[0,1])
bins = np.linspace(0,1,41)
ax.hist(AP[AP.rel=="unrelated"].agreement, bins=bins, color=C_UNR, alpha=.75,
        density=True, label="unrelated mother")
ax.hist(AP[AP.rel=="own"].agreement, bins=bins, histtype="step", color=C_OWN, lw=1.5,
        density=True, label="own mother")
ax.set_xlabel("Consensus agreement at\nvariable positions")
ax.set_ylabel("Density")
ax.set_title("Distribution of consensus agreement\nwith own and unrelated mothers", pad=4)
ax.legend(frameon=False, fontsize=7.0, loc="upper left", handlelength=1.0, borderpad=.1)
ax.text(-0.30,1.13,"b",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

# b: paired per child
ax = fig.add_subplot(gs[0,2])
vals = [100*P["own_identical_frac"], 100*P["unrel_identical_frac"]]
ax.bar([0,1], vals, 0.55, color=[C_OWN, C_UNR])
for i,v in enumerate(vals): ax.text(i, v+1.6, "%.0f%%" % v, ha="center", fontsize=7.5)
ax.set_xticks([0,1]); ax.set_xticklabels(["own\nmother","unrelated\nmother"])
ax.set_ylabel("Comparisons identical (%)", labelpad=2)
ax.set_ylim(0,62)
ax.set_title("Comparisons identical at every\nshared variable position", pad=4)
ax.text(-0.30,1.13,"c",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

# e: depth quartiles
ax = fig.add_subplot(gs[1,0])
ax.scatter(PCP.unrelated, PCP.own, s=13, color=C_OWN, alpha=.75, lw=0)
lim=[0.35,1.03]; ax.plot(lim,lim,color="#4a4a4a",lw=.8,ls="--")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Median vs unrelated mothers"); ax.set_ylabel("vs own mother")
ax.set_title("Per-sample agreement with own\nversus unrelated mothers", pad=4)
ax.text(-0.32,1.13,"d",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

# c: permutation null
ax = fig.add_subplot(gs[1,1])
rs = np.random.RandomState(1)
FS = json.load(open("source_data/_all/strain_family_summary.json"))
null = pd.read_csv("source_data/_all/strain_family_null.csv").null_contrast.values
ax.hist(null, bins=34, color=C_UNR, alpha=.8)
ax.set_xlim(min(null.min()*1.15, -0.02), FS["contrast"]*1.18)
ax.axvline(FS["contrast"], color=C_OWN, lw=1.8)
ax.set_xlabel("Own − unrelated agreement"); ax.set_ylabel("Permutations")
# The observed value, the null median and the P are annotated inside the panel; the
# title names the quantity.
ax.set_title("Family-level agreement excess against\nthe family-label permutation null", pad=4)
ax.text(0.03, 0.97, "%d families: %+.2f vs null %+.3f, P ≤ %.4f"
        % (24, FS["contrast"], FS["null_median"], FS["p_empirical"]),
        transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color="#595959")
ax.annotate("observed", xy=(FS["contrast"], 60), xytext=(FS["contrast"]-0.055, 60),
            fontsize=7.0, color=C_OWN, ha="right", va="center",
            arrowprops=dict(arrowstyle="-", lw=.7, color=C_OWN))
ax.text(-0.30,1.13,"e",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

# d: identical-strain fraction
ax = fig.add_subplot(gs[1,2])
AP["dq"] = pd.qcut(AP.dep_min.rank(method="first"), 4, labels=["Q1","Q2","Q3","Q4"])
xs, ow, un, labs = [], [], [], []
for k,(q,g) in enumerate(AP.groupby("dq", observed=True)):
    xs.append(k); ow.append(g[g.rel=="own"].agreement.median())
    un.append(g[g.rel=="unrelated"].agreement.median())
    labs.append("")  # filled after the loop from true bin boundaries
ax.plot(xs, ow, "o-", color=C_OWN, ms=4, lw=1.3, label="own")
ax.plot(xs, un, "s-", color=C_UNR, ms=4, lw=1.3, label="unrelated")
_mins = [AP[AP.dq == q].dep_min.min() for q in ["Q1","Q2","Q3","Q4"]]
labs = ["[%.0f,%.0f)" % (_mins[k], _mins[k+1]) for k in range(3)] + ["\u2265%.0f" % _mins[3]]
ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=7.0)
ax.set_xlabel("Joint sequencing depth (×)"); ax.set_ylabel("Median agreement")
ax.set_ylim(0.6,1.04)
ax.set_title("Consensus agreement with own and\nunrelated mothers by joint depth", pad=4)
ax.legend(frameon=False, fontsize=7.0, loc="lower left", handlelength=1.1,
          borderpad=.1, bbox_to_anchor=(0.0, 0.02))
ax.text(-0.30,1.13,"f",transform=ax.transAxes,fontsize=10.0,fontweight="bold")

# f: why all-sites hides it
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
fig.savefig("figures/Figure_3.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_3.pdf", bbox_inches="tight")
