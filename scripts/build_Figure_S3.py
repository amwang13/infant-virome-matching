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


AP = pd.read_csv("source_data/_all/strain_polymorphic.csv")
AA = pd.read_csv("source_data/_all/strain_agreement.csv")
PSit = pd.read_csv("source_data/_all/polymorphic_sites.csv")
PCP = pd.read_csv("source_data/_all/strain_poly_per_child.csv")
P = json.load(open("source_data/_all/strain_poly_summary.json"))

C_OWN="#1b6ca8"; C_UNR="#8a8a8a"; C_ALT="#b8500f"

def panel_letter(ax, letter):
    ax.text(-0.30, 1.13, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold")

fig2 = plt.figure(figsize=(7.09, 5.13))
gs = fig2.add_gridspec(2, 3, hspace=1.05, wspace=0.78, left=0.10, right=0.985, top=0.875, bottom=0.12)

# a: polymorphic fraction per genome
ax = fig2.add_subplot(gs[0,0])
frac = 100*PSit.n_polymorphic/PSit.n_called.replace(0,np.nan)
ax.hist(frac.dropna(), bins=np.linspace(0, min(30, frac.max()), 34), color=C_UNR, alpha=.8)
ax.axvline(frac.median(), color=C_OWN, lw=1.5)
ax.set_xlabel("Variable positions per genome (%)"); ax.set_ylabel("Genomes")
ax.set_title("Few positions vary\nper genome", pad=4)
panel_letter(ax, "a")

# b: per-genome own vs unrelated
ax = fig2.add_subplot(gs[0,1])
o_pos = AP[AP.rel=="own"].n_pos; u_pos = AP[AP.rel=="unrelated"].n_pos
bins = np.logspace(np.log10(20), np.log10(AP.n_pos.max()*1.1), 30)
ax.hist(u_pos, bins=bins, color=C_UNR, alpha=.7, density=True, label="unrelated")
ax.hist(o_pos, bins=bins, histtype="step", color=C_OWN, lw=1.4, density=True, label="own")
ax.set_xscale("log"); ax.set_xlabel("Shared variable positions"); ax.set_ylabel("Density")
ax.set_title("Similar position counts\nin both arms", pad=4)
ax.legend(frameon=False, fontsize=7.0, loc="upper right", handlelength=1.0, borderpad=.1)
panel_letter(ax, "b")

# c: agreement vs number of shared positions, the two relationships side by side.
# The overlay this replaces drew 6,000 own points on top of 6,000 unrelated points in the
# same axes, where the denser cloud hides the sparser one. Two panels on identical axes let
# the reader compare without either layer occluding the other.
_sub = gs[0,2].subgridspec(1, 2, wspace=0.07)
_n = {}
_axes = []
for _k, (rel, col, lab) in enumerate([("own", C_OWN, "own mother"), ("unrelated", C_UNR, "unrelated")]):
    ax = fig2.add_subplot(_sub[0, _k])
    sdat = AP[AP.rel == rel]
    s_ = sdat.sample(n=min(len(sdat), 6000), random_state=7) if len(sdat) > 6000 else sdat
    _n[rel] = (len(s_), len(sdat))
    ax.scatter(s_.n_pos, s_.agreement, s=1.6, color=col, alpha=.30, lw=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_xlim(AP.n_pos.min() * 0.8, AP.n_pos.max() * 1.25)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(lab, pad=3, fontsize=7.2, color=col)
    if _k == 0:
        ax.set_ylabel("Consensus agreement", labelpad=1)
    else:
        ax.set_yticklabels([])
    _axes.append(ax)
_axes[0].set_xlabel("Shared variable positions", x=1.04)
_axes[0].text(-0.42, 1.22, "c", transform=_axes[0].transAxes, fontsize=10.0, fontweight="bold")
ax = _axes[0]

# e: all-positions vs variable-only, per child
ax = fig2.add_subplot(gs[1,0])
ax.hist(PCP.delta, bins=26, color=C_UNR, alpha=.8)
ax.axvline(0, color="#4a4a4a", lw=.9, ls="--")
ax.axvline(PCP.delta.median(), color=C_OWN, lw=1.5)
ax.set_xlabel("Own − unrelated agreement"); ax.set_ylabel("Child samples")
ax.set_title("Positive in %d of %d\nchild samples" % ((PCP.delta>0).sum(), len(PCP)), pad=4)
panel_letter(ax, "d")

ax = fig2.add_subplot(gs[1,1])
g = AP.groupby(["genome","rel"]).agreement.median().unstack().dropna()
ax.scatter(g["unrelated"], g["own"], s=10, color=C_OWN, alpha=.65, lw=0)
ax.plot([0,1],[0,1], color=C_UNR, lw=.9, ls="--")
ax.set_xlim(-0.03,1.05); ax.set_ylim(-0.03,1.05)
ax.set_xlabel("Median vs unrelated mothers"); ax.set_ylabel("vs own mother")
ax.set_title("Above the diagonal for\n%d of %d genomes" % ((g["own"]>g["unrelated"]).sum(), len(g)), pad=4)
panel_letter(ax, "e")

# c: shared positions per comparison
ax = fig2.add_subplot(gs[1,2])
per_all = []
for r, d in AA.groupby("run"):
    kf = d.family.iloc[0]
    ow = d[d.mother_family==kf].agreement; un = d[d.mother_family!=kf].agreement
    if len(ow) and len(un): per_all.append(dict(run=r, delta=ow.median()-un.median()))
PA = pd.DataFrame(per_all).set_index("run")
jj = PA.join(PCP.set_index("run")[["delta"]], rsuffix="_poly").dropna()
ax.scatter(jj.delta, jj.delta_poly, s=11, color=C_OWN, alpha=.7, lw=0)
lim = [-0.02, max(jj.delta_poly.max(), jj.delta.max())*1.1]
ax.plot(lim, lim, color=C_UNR, lw=.9, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("All called positions"); ax.set_ylabel("Variable positions only", labelpad=1)
ax.set_title("Restriction increases\nthe contrast", pad=8)
panel_letter(ax, "f")

# f: per-child contrast distribution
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

_fit_tick_labels(fig2)
fig2.savefig("figures/Figure_S3.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig2.savefig("figures/Figure_S3.pdf", bbox_inches="tight")
