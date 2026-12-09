import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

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

IS = pd.read_csv('source_data/_all/infant_sample_level.csv')
SW = pd.read_csv('source_data/_all/q1_variant_sweep_display.csv')
q1 = json.load(open('source_data/_all/q1_highB.json'))
TD = pd.read_csv('source_data/_all/temporal_direction.csv')
PS = pd.read_csv('source_data/_all/persistence_strains.csv')

C_INF = "#1b6ca8"; C_ADU = "#8a8a8a"; C_ACC = "#b8500f"
NAME = {2.0: "Tett 2019", 21.0: "Carter 2023"}

fig = plt.figure(figsize=(7.09, 5.70))
gs = fig.add_gridspec(2, 3, hspace=0.72, wspace=0.58,
                      left=0.115, right=0.985, top=0.885, bottom=0.10)

for k, (st, axpos) in enumerate([(2.0, gs[0, 0]), (21.0, gs[0, 1])]):
    ax = fig.add_subplot(axpos)
    d = IS[IS.study == st]; rs = np.random.RandomState(3 + k)
    for grp, col, off in [("adult", C_ADU, -0.18), ("infant", C_INF, 0.18)]:
        v = d.loc[d.grp == grp, "med_prev"].values
        # boxes carry the comparison the AUC in the title is about; points stay so the
        # reader can see the group sizes, which differ by an order of magnitude here
        ax.boxplot([v], positions=[off], widths=0.22, showfliers=False, patch_artist=True,
                   zorder=1, medianprops=dict(color=col, lw=1.6),
                   boxprops=dict(facecolor="white", edgecolor=col, lw=.8),
                   whiskerprops=dict(color=col, lw=.8), capprops=dict(color=col, lw=.8))
        ax.scatter(off + rs.normal(0, .055, len(v)), v, s=7, color=col, alpha=.55, lw=0, zorder=2)
    ax.set_xticks([-0.18, 0.18])
    # the younger group includes three-year-olds, so it is not labelled "infants"
    ax.set_xticklabels(["adults\n(n=%d)" % (d.grp == "adult").sum(),
                        "young children\n\u22643 y (n=%d)" % (d.grp == "infant").sum()],
                       fontsize=7.0)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylabel("Median prevalence of the\nviruses that sample carries")
    kk = "study%d_drop_single" % int(st)
    ax.set_title("%s\nAUC %.3f, P %s" % (NAME[st], q1[kk]["observed"],
                 ("≤ 1×10⁻⁴" if q1[kk]["p"] < 2e-4 else "= %.4f" % q1[kk]["p"])), pad=4)
    ax.text(-0.38 if k == 0 else -0.26, 1.12, "ab"[k], transform=ax.transAxes, fontsize=10.0, fontweight="bold")

ax = fig.add_subplot(gs[0, 2])
cal = SW[SW.Matching == "unmatched (calibration)"]; bias = cal["Null median"] - 0.5
ax.barh(np.arange(len(cal)), bias, color=[C_ACC if b > 0 else C_INF for b in bias])
ax.axvline(0, color="#4a4a4a", lw=.9)
# each bar is one study-by-inclusion-rule combination, so the rows are named rather than
# left as an unlabelled axis
_lab = ["%s\n%s" % (NAME[float(s)], r.replace("_", " "))
        for s, r in zip(cal.Study, cal["Inclusion rule"])]
ax.set_yticks(np.arange(len(cal))); ax.set_yticklabels(_lab, fontsize=6.3)
ax.set_xlabel("Bias of the raw statistic on data\nwith no age effect (AUC − 0.5)")
ax.set_title("The raw statistic is biased, and\nthe bias changes sign", pad=4)
ax.set_ylim(-1.6, len(cal) + 0.6)
ax.text(.02, .06, "span %+.2f to %+.2f" % (bias.min(), bias.max()), transform=ax.transAxes,
        fontsize=6.8, color="#4a4a4a")
ax.text(-0.26, 1.12, "c", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

ax = fig.add_subplot(gs[1, 0])
ok = SW[SW.Degenerate != "yes"]; dg = SW[SW.Degenerate == "yes"]
ax.scatter(ok["Observed − null"], np.arange(len(ok)), s=9, color=C_INF, lw=0, label="usable (21)")
ax.scatter(dg["Observed − null"], np.arange(len(ok), len(ok) + len(dg)), s=9, color=C_ACC, lw=0,
           marker="s", label="degenerate null (3)")
ax.axvline(0, color="#4a4a4a", lw=.9)
ax.set_xlabel("Observed − own null (AUC)"); ax.set_ylabel("Analysis variant"); ax.set_yticks([])
ax.set_title("All 24 below own null;\n3 nulls degenerate", pad=4)
ax.legend(frameon=False, fontsize=6.8, loc="lower left", handlelength=.9, borderpad=.1,
          bbox_to_anchor=(-0.02, -0.03))
ax.set_ylim(-2.5, len(SW) + 1.5)
ax.text(-0.26, 1.12, "d", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

ax = fig.add_subplot(gs[1, 1])
# Both bars in a class now come from the same families. The earlier version drew each bar
# over whatever families had strains of that type, so the common-virus pair compared 13
# families against 21 and the 7.6-point gap it showed was a difference in which families
# were counted, not in retention: on the 13 families that have both, the two values are
# 84.4% and 84.4%.
RET = pd.read_csv("source_data/_all/retention_paired.csv").set_index("stratum")
order = ["rare", "uncommon", "common"]; w = 0.36
RET = RET.reindex(order)
for j2, (col_mean, col_sem, col, lab) in enumerate([
        ("nonmaternal_mean", "nonmaternal_sem", C_ADU, "not in mother"),
        ("maternal_mean", "maternal_sem", "#6a51a3", "in mother")]):
    ax.bar(np.arange(3) + (j2 - 0.5) * w, RET[col_mean].values, w, yerr=RET[col_sem].values,
           color=col, label=lab, error_kw=dict(elinewidth=.8, ecolor="#4a4a4a", capsize=1.5))
ax.set_xticks(range(3))
ax.set_xticklabels(["%s\n%d fam" % (s, n) for s, n in zip(order, RET.n_families_paired)])
ax.set_ylabel("Fraction still detected\nat last timepoint")
# the separate within-stratum tests do not establish that the effect differs between
# strata; the title states where the paired contrast was detected, not a comparison.
ax.set_title("Paired contrast detected in\nthe rare stratum", pad=4)
ax.legend(frameon=False, fontsize=6.9, loc="upper center", bbox_to_anchor=(0.5, 0.92),
          handlelength=1.0, borderpad=.1, ncol=2, columnspacing=1.0)
ax.set_ylim(0, 1.30)
for k, (st, r) in enumerate(RET.iterrows()):
    ax.text(k, 1.03, "P = %s" % ("%.3f" % r.wilcoxon_p if r.wilcoxon_p >= 0.001 else "<0.001"),
            ha="center", fontsize=6.3, color="#4a4a4a")
ax.text(0.02, 0.955, "paired families, Wilcoxon signed-rank", transform=ax.transAxes,
        fontsize=6.3, color="#4a4a4a")
ax.text(-0.30, 1.12, "e", transform=ax.transAxes, fontsize=10.0, fontweight="bold")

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
fig.savefig("figures/Figure_4.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig.savefig("figures/Figure_4.pdf", bbox_inches="tight")
