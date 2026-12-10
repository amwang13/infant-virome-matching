import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

DF = pd.read_csv('source_data/_all/delivery_family_level.csv')
DM = pd.read_csv('source_data/_all/delivery_matched.csv')

# Reproduce matched vaginal subset
cs = DM[DM["mode"] == "C-section"]
va = DM[DM["mode"] == "Vaginal"]
cand = va.copy()
picks = []
for t in np.log10(cs.rich.values):
    j = (np.abs(np.log10(cand.rich.values) - t)).argmin()
    picks.append(cand.index[j])
    cand = cand.drop(cand.index[j])
VM = va.loc[picks]

C_VAG = "#1b6ca8"
C_CS = "#b8500f"
C_UNR = "#8a8a8a"

fig = plt.figure(figsize=(7.09, 3.19))
gs = fig.add_gridspec(1, 2, wspace=0.44, left=0.105, right=0.985, top=0.79, bottom=0.24)

ax = fig.add_subplot(gs[0, 0])
rs = np.random.RandomState(11)
for k, (m, col) in enumerate([("Vaginal", C_VAG), ("C-section", C_CS)]):
    v = DF.loc[DF["mode"] == m, "exc"].values
    # the caesarean arm has four families; a box there would read as a distribution it
    # cannot support, so only the larger arm is boxed and every point is drawn in both
    if len(v) >= 10:
        ax.boxplot([v], positions=[k], widths=0.30, showfliers=False, patch_artist=True,
                   zorder=1, medianprops=dict(color=col, lw=1.6),
                   boxprops=dict(facecolor="white", edgecolor=col, lw=.8),
                   whiskerprops=dict(color=col, lw=.8), capprops=dict(color=col, lw=.8))
    else:
        ax.plot([k - .19, k + .19], [np.median(v)] * 2, color=col, lw=1.9, solid_capstyle="butt")
        ax.text(k, max(v) + 0.035, "n = %d" % len(v), ha="center", fontsize=6.8, color=col)
    ax.scatter(k + rs.normal(0, .06, len(v)), v, s=13, color=col, alpha=.75, lw=0, zorder=2)
ax.axhline(0, color=C_UNR, lw=.8)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Vaginal\n(28 families)", "C-section\n(4 families)"])
ax.set_xlim(-0.45, 1.45)
ax.set_ylabel("Own-mother excess sharing\n(per family)")
ax.set_title("Own-mother sharing excess per family\nby delivery mode (exploratory)", pad=4)
ax.text(-0.235, 1.12, "a", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

ax = fig.add_subplot(gs[0, 1])
FLOOR = 0.05
_v = DM[DM["mode"] == "Vaginal"]; _c = DM[DM["mode"] == "C-section"]
arms = [
    ("Vaginal all\n%d samples\n%d families" % (len(_v), _v.family.nunique()), _v, C_VAG),
    ("Vaginal matched\n%d samples\n%d families" % (len(VM), VM.family.nunique()), VM, C_VAG),
    ("C-section\n%d samples\n%d families" % (len(_c), _c.family.nunique()), _c, C_CS),
]
for k, (lab, d, col) in enumerate(arms):
    v = d.ratio.dropna().values
    hi = v[v >= FLOOR]
    lo = v[v < FLOOR]
    if len(v) >= 10:
        # the box summarises every observed ratio. The values below 0.05 are measured, not
        # censored -- a pseudocount keeps each one defined -- so excluding them from the box
        # would summarise a subset while plotting the whole. Only their drawn position is a
        # display convention: they are placed at a floor so the log axis need not span four
        # decades, and the caption gives their count per arm.
        ax.boxplot([v], positions=[k], widths=0.30, showfliers=False, patch_artist=True,
                   zorder=1, medianprops=dict(color=col, lw=1.6),
                   boxprops=dict(facecolor="white", edgecolor=col, lw=.8),
                   whiskerprops=dict(color=col, lw=.8), capprops=dict(color=col, lw=.8))
    else:
        ax.plot([k - .19, k + .19], [np.median(v)] * 2, color=col, lw=1.9, solid_capstyle="butt")
    ax.scatter(k + rs.normal(0, .06, len(hi)), hi, s=12, color=col, alpha=.72, lw=0, zorder=2)
    if len(lo):
        ax.scatter(k + rs.normal(0, .06, len(lo)), np.full(len(lo), FLOOR * 0.60), s=12,
                   color=col, alpha=.45, lw=0, marker="v", zorder=2)
ax.axhline(1, color=C_UNR, lw=.8, ls="--")
ax.axhline(FLOOR * 0.80, color="#c8c8c8", lw=.7, ls=":")
ax.set_yscale("log")
ax.set_ylim(FLOOR * 0.42, 26)
ax.set_xticks(range(3))
ax.set_xticklabels([a[0] for a in arms])
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Own / unrelated\nsharing ratio")
ax.set_title("Sharing ratios by delivery mode\nand richness matching", pad=4)
ax.text(.99, .955, "dashed = no excess", transform=ax.transAxes, fontsize=6.6, color=C_UNR, ha="right")
ax.text(-0.235, 1.12, "b", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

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
fig.savefig("figures/Figure_S5.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_S5.pdf", bbox_inches="tight")
