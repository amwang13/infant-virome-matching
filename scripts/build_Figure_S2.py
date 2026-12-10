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


SP = pd.read_csv("source_data/_all/stratum_pairs.csv")
SE = pd.read_csv("source_data/_all/stratum_excess.csv").set_index("stratum")
CP = pd.read_csv("source_data/_all/child_carried_prevalence.csv")
TW = pd.read_csv("source_data/_all/twin_family_pairs.csv")
TWA = json.load(open("source_data/_all/twin_stratum_auc.json"))

C_OWN = "#1b6ca8"
C_UNR = "#8a8a8a"
C_TWIN = "#6a51a3"
STR = ["rare", "uncommon", "common"]
LAB = ["rare\n(≤10%)", "uncommon\n(10–30%)", "common\n(>30%)"]

def panel_letter(ax, letter):
    ax.text(-0.30, 1.14, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold")

fig3 = plt.figure(figsize=(7.09, 5.13))
gs = fig3.add_gridspec(2, 3, hspace=0.80, wspace=0.52, left=0.10, right=0.985, top=0.875, bottom=0.12)

# a: own vs unrelated per stratum, raw pairs
ax = fig3.add_subplot(gs[0, 0])
rs = np.random.RandomState(11)
for k, st in enumerate(STR):
    for rel, col, off, sz, al in [("unrelated", C_UNR, -0.19, 3, .18), ("own", C_OWN, 0.19, 10, .8)]:
        v = SP[(SP.stratum == st) & (SP.rel == rel)].frac.values
        ax.scatter(k + off + rs.normal(0, .05, len(v)), v, s=sz, color=col, alpha=al, lw=0)
        ax.plot([k + off - .14, k + off + .14], [np.median(v)] * 2, color=col, lw=1.6, solid_capstyle="butt")
ax.set_xticks(range(3))
ax.set_xticklabels(LAB, fontsize=7.0)
ax.set_ylabel("Fraction of the child's viruses\nin that stratum shared")
ax.set_title("Viral sharing with own and unrelated\nmothers by prevalence", pad=4)
ax.set_ylim(-0.04, 1.14)
ax.text(0.02, 0.96, "own", color=C_OWN, fontsize=7.2, transform=ax.transAxes)
ax.text(0.02, 0.88, "unrelated", color=C_UNR, fontsize=7.2, transform=ax.transAxes)
panel_letter(ax, "a")

# b: excess with its own null per stratum
ax = fig3.add_subplot(gs[0, 1])
x = np.arange(3)
obs = [SE.observed[s] for s in STR]
lo = [SE.null_lo[s] for s in STR]
hi = [SE.null_hi[s] for s in STR]
nm = [SE.null_median[s] for s in STR]
ax.bar(x, obs, 0.5, color=C_OWN)
ax.errorbar(x, nm, yerr=[np.array(nm) - np.array(lo), np.array(hi) - np.array(nm)],
            fmt="_", color="#4a4a4a", ms=8, lw=.9, capsize=2)
for xi, v in zip(x, obs):
    ax.text(xi, v + 0.03, "%+.2f" % v, ha="center", fontsize=7.2)
ax.set_xticks(x)
ax.set_xticklabels(LAB, fontsize=7.0)
ax.set_ylabel("Own − unrelated excess")
ax.set_ylim(-0.06, 1.02)
ax.set_title("Own-mother sharing excess versus\nthe permutation null", pad=4)
ax.text(0.02, 0.985, "Grey intervals: central 95% of\nthe permutation null",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="#4a4a4a")
panel_letter(ax, "b")

# c: zero-sharing fraction — the specificity mechanism
ax = fig3.add_subplot(gs[0, 2])
z = [100 * (SP[(SP.stratum == s) & (SP.rel == "unrelated")].frac == 0).mean() for s in STR]
ax.bar(x, z, 0.5, color=C_UNR)
for xi, v in zip(x, z):
    ax.text(xi, v + 1.8, "%.0f%%" % v, ha="center", fontsize=7.2)
ax.set_xticks(x)
ax.set_xticklabels(LAB, fontsize=7.0)
ax.set_ylabel("Unrelated pairs with no\nshared vOTUs (%)")
ax.set_ylim(0, 88)
ax.set_title("Unrelated pairs less often\nshare rare vOTUs", pad=4)
panel_letter(ax, "c")

# d: prevalence distribution of what children carry
ax = fig3.add_subplot(gs[1, 0])
ax.hist(100 * CP.prevalence, bins=np.linspace(0, 100, 41), color=C_UNR, alpha=.8)
for v, c in [(10, C_OWN), (30, C_TWIN)]:
    ax.axvline(v, color=c, lw=1.2, ls="--")
ax.set_xlabel("Prevalence among the 32 mothers (%)")
ax.set_ylabel("Child–virus observations")
ax.set_title("Most carried viruses are rare\nwithin the cohort", pad=4)
ax.text(0.13, 0.85, "10%", color=C_OWN, fontsize=6.9, transform=ax.transAxes)
ax.text(0.33, 0.85, "30%", color=C_TWIN, fontsize=6.9, transform=ax.transAxes)
panel_letter(ax, "d")

# e: twin pairs by stratum, raw
ax = fig3.add_subplot(gs[1, 1])
# All three prevalence classes under one inclusion rule. The earlier version showed rare and
# uncommon under the stricter rule, which leaves the common class empty, so the class the
# text calls uninformative never appeared. Every class here uses the relaxed rule (at least
# one virus of that class per individual), the rule under which all three are evaluable; the
# AUCs match the relaxed rows of Table S5.
TWR = pd.read_csv("source_data/_all/twin_pairs_relaxed.csv")
_ST = ["rare", "uncommon", "common"]
for k, st in enumerate(_ST):
    for rel, col, off, sz, al in [("unrelated", C_UNR, -0.19, 3, .2), ("twin", C_TWIN, 0.19, 11, .85)]:
        v = TWR[(TWR.stratum == st) & (TWR.rel == rel)].jac.values
        if not len(v):
            continue
        ax.scatter(k + off + rs.normal(0, .05, len(v)), v, s=sz, color=col, alpha=al, lw=0)
        ax.plot([k + off - .14, k + off + .14], [np.median(v)] * 2, color=col, lw=1.6,
                solid_capstyle="butt")
    _nt = int(((TWR.stratum == st) & (TWR.rel == "twin")).sum())
    _nu = int(((TWR.stratum == st) & (TWR.rel == "unrelated")).sum())
    _t = TWR[(TWR.stratum == st) & (TWR.rel == "twin")].jac.values
    _u = TWR[(TWR.stratum == st) & (TWR.rel == "unrelated")].jac.values
    _a = float(np.mean([(1.0 if x > y else 0.5 if x == y else 0.0) for x in _t for y in _u]))
    ax.text(k, 1.30, "%.3f" % _a, ha="center", fontsize=7.0, color=C_TWIN)
    ax.text(k, 1.17, "%d vs %d" % (_nt, _nu), ha="center", fontsize=6.3, color="#595959")
ax.set_xticks(range(3))
ax.set_xticklabels(["rare\n(\u226410%)", "uncommon\n(10\u201330%)", "common\n(>30%)"], fontsize=6.8)
ax.text(0.01, 0.995, "AUC above, pairs below", transform=ax.transAxes,
        ha="left", va="top", fontsize=6.3, color="#595959")
ax.set_ylabel("Jaccard sharing")
ax.set_ylim(-0.04, 1.46)
ax.set_title("Discrimination falls as\nprevalence rises", pad=4)
# an explicit key: the colours are not otherwise identified in this panel
ax.scatter([], [], s=11, color=C_TWIN, label="co-twin")
ax.scatter([], [], s=11, color=C_UNR, label="unrelated")
ax.legend(frameon=False, fontsize=6.5, loc="center left", handlelength=.9,
          borderpad=.1, labelspacing=.25)
panel_letter(ax, "e")

# f: magnitude vs discriminability, all three classes on the same inclusion rule as e
ax = fig3.add_subplot(gs[1, 2])
_raw, _auc = [], []
for st in _ST:
    t = TWR[(TWR.stratum == st) & (TWR.rel == "twin")].jac.values
    u = TWR[(TWR.stratum == st) & (TWR.rel == "unrelated")].jac.values
    _raw.append(float(np.median(t) - np.median(u)))
    _auc.append(float(np.mean([(1.0 if x > y else 0.5 if x == y else 0.0) for x in t for y in u])))
_raw, _auc = np.array(_raw), np.array(_auc)
x2 = np.arange(3); w = 0.36
ax.bar(x2 - w / 2, _raw, w, color=C_UNR)
ax.bar(x2 + w / 2, 2 * np.abs(_auc - 0.5), w, color=C_TWIN)
for xi, v in zip(x2 - w / 2, _raw):
    ax.text(xi, v + 0.02, "%.2f" % v, ha="right", fontsize=7.0)
for xi, v in zip(x2 + w / 2, 2 * np.abs(_auc - 0.5)):
    ax.text(xi, v + 0.02, "%.2f" % v, ha="left", fontsize=7.0)
ax.set_xticks(x2); ax.set_xticklabels(["rare", "uncommon", "common"], fontsize=7.0)
ax.set_ylabel("Effect on a 0\u20131 scale")
ax.set_ylim(0, 1.34)
ax.set_title("Magnitude and specificity\ndisagree in direction", pad=4)
ax.text(0.02, 0.955, "raw difference in median sharing", transform=ax.transAxes,
        fontsize=6.5, color=C_UNR)
ax.text(0.02, 0.885, "discriminability (2\u00b7|AUC\u22120.5|)", transform=ax.transAxes,
        fontsize=6.5, color=C_TWIN)
panel_letter(ax, "f")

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

_fit_tick_labels(fig3)
fig3.savefig("figures/Figure_S2.png", dpi=400, bbox_inches="tight")
# journals ask for an editable vector file alongside the raster version
fig3.savefig("figures/Figure_S2.pdf", bbox_inches="tight")
