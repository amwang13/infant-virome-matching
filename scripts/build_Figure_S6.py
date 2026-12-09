"""Figure S6. What kind of virus carries the family-specific signal.

(a) composition of the three prevalence strata by the bacterial phylum each virus is
    predicted to infect.
(b) within the rare stratum, the own-minus-unrelated sharing excess per predicted host
    phylum, one point per family, with the family-resampled interval.

Run from the package root:  python3 scripts/build_Figure_S6.py
Reads  tables/tableS15_host_composition.csv
       source_data/_all/host_excess_by_family.csv
       data/sample_by_votu_detections.csv.gz, data/manifest_mother_child_matching.csv,
       data/votu_annotation.csv.gz   (for the stratum composition in panel a)
Writes figures/Figure_S6.png and figures/Figure_S6.pdf
"""
from collections import Counter

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def apply_figure_style(sizes=(9, 8, 7.5)):
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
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


def panel_letter(ax, letter, dx=-0.17, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight='bold',
            ha='left', va='bottom')


apply_figure_style()

# one hue per bacterial phylum, threaded across both panels
PHY = ["Bacteroidota", "Firmicutes_A", "Proteobacteria", "Actinobacteriota",
       "Firmicutes", "Firmicutes_C"]
COL = {"Bacteroidota": "#1b6ca8", "Firmicutes_A": "#e08214", "Proteobacteria": "#6a51a3",
       "Actinobacteriota": "#2c7d59", "Firmicutes": "#b8500f", "Firmicutes_C": "#8c6d31"}
GREY = "#595959"

# ---- panel a: stratum composition ----
D = pd.read_csv("data/sample_by_votu_detections.csv.gz")
MM = pd.read_csv("data/manifest_mother_child_matching.csv")
ANN = pd.read_csv("data/votu_annotation.csv.gz").set_index("votu")
D = D[D.run_accession.isin(set(MM[MM.depth_pass].run_accession)) & (D.covered_fraction >= 0.50)]
MR = MM[(MM.role == "Mother") & MM.depth_pass]
CR = MM[(MM.role == "Child") & MM.depth_pass]
FAMS = sorted(set(MR.family) & set(CR.family))
FAM = dict(zip(MM.run_accession, MM.family))
ROLE = dict(zip(MM.run_accession, MM.role))
det = {r: set(g.votu) for r, g in D.groupby("run_accession")}
MOTHER = {f: set().union(*[det.get(r, set()) for r in MR.loc[MR.family == f].run_accession])
          for f in FAMS}
CHILD = {r: s for r, s in det.items()
         if ROLE.get(r) == "Child" and FAM.get(r) in FAMS and len(s) >= 5}
carried = Counter(v for s in MOTHER.values() for v in s)
NF = len(FAMS)


def stratum(v):
    p = carried.get(v, 0) / NF
    return "rare" if p <= 0.10 else ("uncommon" if p <= 0.30 else "common")


def phylum(s):
    if not isinstance(s, str):
        return None
    for part in s.split(";"):
        if part.startswith("p__"):
            return part[3:]
    return None


seen = sorted(set(carried) | {v for s in CHILD.values() for v in s})
A = pd.DataFrame({"votu": seen})
A["stratum"] = A.votu.map(stratum)
A["phylum"] = A.votu.map(ANN.host_lineage).map(phylum)
A = A.dropna(subset=["phylum"])
A.loc[~A.phylum.isin(PHY), "phylum"] = "other"

ORDER = ["rare", "uncommon", "common"]
LAB = {"rare": "rare\n(\u226410%)", "uncommon": "uncommon\n(10\u201330%)", "common": "common\n(>30%)"}
ct = pd.crosstab(A.stratum, A.phylum).reindex(ORDER)
frac = 100 * ct.div(ct.sum(1), axis=0)
stack_order = PHY + ["other"]

fig = plt.figure(figsize=(7.09, 3.35))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.30], wspace=0.52,
                      left=0.085, right=0.985, top=0.76, bottom=0.235)

ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(ORDER))
bottom = np.zeros(len(ORDER))
for p in stack_order:
    if p not in frac.columns:
        continue
    v = frac[p].values
    ax.bar(x, v, bottom=bottom, width=0.68, color=COL.get(p, "#c7c7c7"),
           edgecolor="white", linewidth=0.4, label=p.replace("_", " "))
    bottom += v
ax.set_xticks(x)
ax.set_xticklabels([LAB[s] for s in ORDER])
ax.set_ylabel("vOTUs detected in the cohort (%)")
ax.set_ylim(0, 100)
ax.set_title("Common viruses infect Bacteroidota;\nrare ones spread across phyla", pad=7)
# the phylum key is panel b's y-axis, whose tick labels carry the same colours,
# so a legend box here would repeat it
for i, s in enumerate(ORDER):
    ax.text(i, 1.5, "%d" % int(ct.loc[s].sum()), ha="center", va="bottom",
            fontsize=7, color="white")
ax.text(0.02, -0.235, "bar labels are vOTU counts; 'other' pools phyla below 40 vOTUs",
        transform=ax.transAxes, fontsize=6.4, color=GREY, ha="left", va="top")
panel_letter(ax, "a", dx=-0.19)

# ---- panel b: own-minus-unrelated excess within the rare stratum ----
T = pd.read_csv("tables/tableS15_host_composition.csv")
F = pd.read_csv("source_data/_all/host_excess_by_family.csv")
T = T.sort_values("excess", ascending=True)
ax = fig.add_subplot(gs[0, 1])
rs = np.random.RandomState(7)
for i, row in enumerate(T.itertuples(index=False)):
    d = F.loc[F.host_phylum == row.host_phylum, "excess"].values
    c = COL.get(row.host_phylum, GREY)
    ax.scatter(d, i + rs.uniform(-0.14, 0.14, len(d)), s=9, color=c, alpha=0.45,
               linewidths=0, zorder=2)
    ax.plot([row.ci_lo, row.ci_hi], [i, i], color=c, lw=1.6, solid_capstyle="butt", zorder=3)
    ax.plot([row.excess], [i], marker="D", ms=4.4, color=c, zorder=4,
            markeredgecolor="white", markeredgewidth=0.5)
ax.axvline(0, color=GREY, lw=0.9, ls="--", zorder=1)
ax.set_yticks(range(len(T)))
ax.set_yticklabels([r.replace("_", " ") for r in T.host_phylum])
for t, h in zip(ax.get_yticklabels(), T.host_phylum):
    t.set_color(COL.get(h, GREY))
ax.set_xlabel("Own-mother minus unrelated-mother sharing\n(rare viruses, one point per family)")
ax.set_title("Bacteroidota viruses carry four times\nthe family-specific excess", pad=7)
ax.set_ylim(-0.6, len(T) - 0.4)
ax.set_xlim(-0.55, 1.02)
for i, row in enumerate(T.itertuples(index=False)):
    ax.text(1.0, i, "%d fam" % row.n_families, ha="right", va="center",
            fontsize=6.6, color=GREY)
panel_letter(ax, "b", dx=-0.30)

fig.savefig("figures/Figure_S6.png", dpi=400, bbox_inches="tight")
fig.savefig("figures/Figure_S6.pdf", bbox_inches="tight")
print("wrote figures/Figure_S6.png and .pdf")
