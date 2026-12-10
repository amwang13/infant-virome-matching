import pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
import numpy as np, pandas as pd, json
from scipy import stats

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


HM = pd.read_csv("source_data/_all/hook_margin.csv")
HR = pd.read_csv("source_data/_all/hook_ranks.csv")
RA = pd.read_csv("source_data/_all/reunification_ranks_allstrata.csv")
HS = json.load(open("source_data/_all/hook_strict.json"))

HM["margin"] = HM.own - HM.best_other

C_OWN="#1b6ca8"; C_UNR="#8a8a8a"; C_ALT="#b8500f"

def panel_letter(ax, letter):
    ax.text(-0.40, 1.16, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold")

fig = plt.figure(figsize=(7.09, 5.13))
gs = fig.add_gridspec(2, 3, hspace=1.05, wspace=0.62, left=0.10, right=0.985, top=0.875, bottom=0.12)

# a: margin distribution
ax = fig.add_subplot(gs[0,0])
b = np.linspace(HM.margin.min()-0.01, HM.margin.max()+0.01, 34)
ax.hist(HM.margin, bins=b, color=C_UNR, alpha=.8)
ax.axvline(0, color=C_OWN, lw=1.5)
ax.set_xlabel("Own minus best unrelated"); ax.set_ylabel("Child samples")
ax.set_title("Margin is thin for many\nchildren", pad=4)
ax.text(0.62, 0.70, "%d > 0\n%d = 0\n%d < 0" % ((HM.margin>0).sum(), (HM.margin==0).sum(), (HM.margin<0).sum()),
        transform=ax.transAxes, fontsize=7.0)
panel_letter(ax, "a")

# b: accuracy at k, observed vs null
ax = fig.add_subplot(gs[0,1])
eps = 1e-3
ax.scatter(HM.best_other+eps, HM.own+eps, s=11, color=C_OWN, alpha=.7, lw=0)
lim = [eps*0.8, max(HM.own.max(), HM.best_other.max())*1.4]
ax.plot(lim, lim, color=C_UNR, lw=.9, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Jaccard sharing with the best\nunrelated mother")
ax.set_ylabel("Jaccard sharing with\nthe own mother")
ax.set_title("Zeros plotted at 10$^{-3}$;\nline points are ties", pad=4)
panel_letter(ax, "b")

# f: how many mothers tie with the true one
ax = fig.add_subplot(gs[0,2])
RR = pd.read_csv("source_data/_all/rank_richness.csv")
rho, pv = stats.spearmanr(RR.n_kid, RR["rank"])
ax.scatter(RR.n_kid, RR["rank"], s=11, color=C_OWN, alpha=.7, lw=0)
ax.set_xscale("log")
ax.set_xlabel("Viruses detected in the child")
ax.set_ylabel("Rank of the true mother")
ax.set_title("Failures concentrate in\nsparse children ($\\rho$=%+.2f)" % rho, pad=4)
panel_letter(ax, "c")

ax = fig.add_subplot(gs[1,0])
ks = [1,3,5]; obs = [100*HS["topk"][str(k)]["observed"] for k in ks]
nul = [100*HS["topk"][str(k)]["null_median"] for k in ks]
lo  = [100*HS["topk"][str(k)]["null_lo"] for k in ks]; hi = [100*HS["topk"][str(k)]["null_hi"] for k in ks]
x = np.arange(3)
ax.bar(x-0.19, obs, 0.36, color=C_OWN, label="observed")
ax.bar(x+0.19, nul, 0.36, color=C_UNR, label="permuted labels")
ax.errorbar(x+0.19, nul, yerr=[np.array(nul)-np.array(lo), np.array(hi)-np.array(nul)],
            fmt="none", ecolor="#4a4a4a", lw=.8, capsize=1.8)
for xi, v in zip(x-0.19, obs): ax.text(xi, v+2, "%.0f" % v, ha="center", fontsize=7.2)
ax.set_xticks(x); ax.set_xticklabels(["top-1","top-3","top-5"])
ax.set_ylabel("Samples correct (%)"); ax.set_ylim(0, 88)
ax.set_title("Above chance at\nevery cutoff", pad=4)
ax.set_ylim(0, 104)
ax.legend(frameon=False, fontsize=7.0, loc="upper center", ncol=2,
          handlelength=1.0, borderpad=.1, columnspacing=1.0)
panel_letter(ax, "d")

# c: rank ECDF, restricted vs all strata
ax = fig.add_subplot(gs[1,1])
RF = pd.read_csv("source_data/_all/rank_ecdf_by_filtering.csv")
for col_name, lab, col in [("rank_unrestricted", "child's whole set", C_ALT),
                           ("rank_child_filtered", "child's set filtered to\nrare + uncommon", C_OWN)]:
    r = np.sort(RF[col_name].values); y = np.arange(1, len(r)+1)/len(r)
    ax.step(r, 100*y, where="post", color=col, lw=1.4, label=lab)
ax.plot([1,32], [100/32, 100], color=C_UNR, lw=.9, ls="--", label="uniform")
ax.set_xlabel("Rank of the true mother"); ax.set_ylabel("Cumulative (%)")
ax.set_xlim(0.5, 32.5); ax.set_ylim(0, 103)
_t1u = 100*(RF.rank_unrestricted == 1).mean(); _t1f = 100*(RF.rank_child_filtered == 1).mean()
# the paired P is computed here rather than quoted, so the panel cannot drift from the table
_a = (RF.rank_unrestricted == 1).values; _b = (RF.rank_child_filtered == 1).values
_n01, _n10 = int((~_a & _b).sum()), int((_a & ~_b).sum())
_p = stats.binomtest(_n10, _n01 + _n10, 0.5).pvalue if (_n01 + _n10) else 1.0
# no test is quoted here: the 125 curves come from 54 children, so repeated runs are
# not independent and a paired test over runs would overstate its own precision.
ax.set_title("Top-1 %.1f%% unrestricted vs\n%.1f%% filtered" % (_t1u, _t1f), pad=4)
ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.1, borderpad=.1)
panel_letter(ax, "e")

# d: rank vs child richness (are failures just shallow children?)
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
fig.savefig("figures/Figure_S1.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_S1.pdf", bbox_inches="tight")
