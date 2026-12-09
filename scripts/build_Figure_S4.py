import matplotlib as mpl, matplotlib.pyplot as plt
import numpy as np, pandas as pd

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


S = pd.read_csv("source_data/_all/q1_variant_sweep.csv")
C_OBS="#1b6ca8"; C_NULL="#8a8a8a"; C_DEG="#b8500f"
INC = {"keep_all":"keep all", "drop_single":"drop singletons", "min2":"≥2 adults"}
MAT = {"both":"richness + depth", "rich_only":"richness only",
       "depth_only":"depth only", "none":"unmatched"}
ok = S[~S.degenerate]
print("non-degenerate %d/%d | all gaps negative %s | max p %.4f"
      % (len(ok), len(S), bool((ok.gap < 0).all()), ok.p_empirical.max()))

fig = plt.figure(figsize=(7.09, 5.13))
gs = fig.add_gridspec(1, 2, wspace=0.36, width_ratios=[1.45, 1.0])

ax = fig.add_subplot(gs[0, 0])
S2 = S.sort_values(["study","inclusion","matching"]).reset_index(drop=True)
STUDY = {2: "Tett 2019", 21: "Carter 2023"}
ylab = []
for i, r in S2.iterrows():
    ylab.append("%s · %s · %s" % (STUDY[int(r.study)], INC[r.inclusion], MAT[r.matching]))
    ax.plot([r.null_lo, r.null_hi], [i, i], color=C_NULL, lw=2.4, alpha=0.45,
            solid_capstyle="butt", zorder=1)
    ax.plot(r.null_median, i, "|", color=C_NULL, ms=7, mew=1.4, zorder=2)
    ax.plot(r.observed, i, "o", color=C_DEG if r.degenerate else C_OBS, ms=4.2, zorder=3)
ax.set_yticks(range(len(S2))); ax.set_yticklabels(ylab, fontsize=6.5)
ax.invert_yaxis()
ax.axvline(0.5, color="#dddddd", lw=0.7, ls=":", zorder=0)
ax.set_xlabel("Prevalence of carried viruses among adults (AUC)")
ax.set_xlim(0.08, 1.02)
ax.set_title("Every variant places infants below its own null", pad=5)
ax.text(0.985, 0.985, "observed", transform=ax.transAxes, ha="right", va="top",
        fontsize=7.5, color=C_OBS)
ax.text(0.985, 0.940, "null median and 2.5\u201397.5th pct", transform=ax.transAxes, ha="right",
        va="top", fontsize=7.5, color=C_NULL)
ax.text(0.985, 0.895, "degenerate null, P not usable", transform=ax.transAxes,
        ha="right", va="top", fontsize=7.5, color=C_DEG)
ax.text(0.015, 0.015, "study · inclusion rule · matching", transform=ax.transAxes,
        fontsize=6.8, color="#666666", style="italic")
ax.text(-0.14, 1.03, "a", transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom")

ax = fig.add_subplot(gs[0, 1])
cal = S[S.matching == "none"].copy()
cal["lab"] = cal.apply(lambda r: "%s\n%s" % ({2: "Tett 2019", 21: "Carter 2023"}[int(r.study)], INC[r.inclusion]), axis=1)
for i, (_, r) in enumerate(cal.iterrows()):
    ax.plot([r.null_lo, r.null_hi], [i, i], color=C_NULL, lw=2.6, alpha=0.45,
            solid_capstyle="butt", zorder=1)
    ax.plot(r.null_median, i, "o", color=C_NULL, ms=4.6, zorder=3)
    ax.annotate("%+.2f" % (r.null_median - 0.5), (r.null_median, i),
                textcoords="offset points", xytext=(0, 7), ha="center",
                fontsize=7.0, color="#444444")
ax.axvline(0.5, color=C_OBS, lw=1.1, zorder=0)
ax.set_yticks(range(len(cal))); ax.set_yticklabels(cal.lab, fontsize=7.0)
ax.invert_yaxis()
ax.set_xlim(0.15, 1.05); ax.set_ylim(len(cal)-0.4, -0.85)
ax.set_xlabel("Statistic on data with no age effect (AUC)")
ax.set_title("The raw statistic is biased, and\nthe bias changes sign", pad=5)
ax.annotate("unbiased = 0.5", xy=(0.5, -0.62), xytext=(0.70, -0.62),
            fontsize=7.2, color=C_OBS, va="center",
            arrowprops=dict(arrowstyle="-", color=C_OBS, lw=0.7))
ax.text(-0.18, 1.03, "b", transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom")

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
fig.savefig("figures/Figure_S4.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_S4.pdf", bbox_inches="tight")

r_ = fig.canvas.get_renderer()
tx = [(t, t.get_window_extent(r_)) for t in fig.findobj(mpl.text.Text)
      if t.get_text().strip() and t.get_visible()]
tlab = set()
for a_ in fig.axes: tlab |= set(a_.get_xticklabels())|set(a_.get_yticklabels())
ov = [(a.get_text()[:22], b.get_text()[:22]) for i,(a,ba) in enumerate(tx)
      for b,bb in tx[i+1:] if ba.overlaps(bb) and not (a in tlab and b in tlab)]
print("overlaps %d" % len(ov))