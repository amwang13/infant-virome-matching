# Family-specific structure in infant gut viromes enables closed-set mother-child matching

Code and data for the manuscript. Everything here was produced from public sequence data;
no new sequencing was performed. Each figure in the paper is built by one script that reads
only the tables committed in this repository, so every panel can be regenerated from a
clean clone.

## Quick start

    conda env create -f environment.yml
    conda activate infant-virome
    python3 scripts/build_Figure_1.py        # writes figures/Figure_1.png and .pdf

Run every script from the repository root. The figure builders need only pandas, numpy and
matplotlib; nothing reads from the network and nothing writes outside the repository.

## One script per figure

| Figure | Script | Reads from |
|---|---|---|
| Figure 1   | `scripts/build_Figure_1.py` | `source_data`, `tables` |
| Figure 2   | `scripts/build_Figure_2.py` | `source_data` |
| Figure 3   | `scripts/build_Figure_3.py` | `source_data` |
| Figure 4   | `scripts/build_Figure_4.py` | `source_data` |
| Figure S1  | `scripts/build_Figure_S1.py` | `source_data` |
| Figure S2  | `scripts/build_Figure_S2.py` | `source_data` |
| Figure S3  | `scripts/build_Figure_S3.py` | `source_data` |
| Figure S4  | `scripts/build_Figure_S4.py` | `source_data` |
| Figure S5  | `scripts/build_Figure_S5.py` | `source_data` |
| Figure S6  | `scripts/build_Figure_S6.py` | `data`, `source_data`, `tables` |

The other scripts in `scripts/` reproduce the reported statistics;
`## Reproducing the reported analyses` below lists them with their commands and outputs.

## Repository layout

    figures/        the ten figures, PNG at 400 dpi and vector PDF
    tables/         the sixteen supplementary tables as CSV, plus the analysis-set tables
    source_data/    per-observation values behind each panel
    data/           detection table, manifests, vOTU annotation and other analysis inputs
    scripts/        one builder per figure, plus the analysis entry points

## Citation

Cite the paper. If you use the code or the derived tables on their own, please also cite
this repository by its release tag. [Citation block to be completed on acceptance.]

## Licence

MIT, see `LICENSE`. The underlying sequence data are public and carry their own terms;
`## Data sources` below names the accessions. The vOTU annotation in
`data/votu_annotation.csv.gz` is taken unchanged from the Unified Human Gut Virome
catalogue and carries that resource's terms.

---

## Relationship to the paper

This repository carries the code, the figures and the derived tables. The manuscript text
and the response to reviewers are not deposited here; they are available from the journal.
Figure and table numbering follows the paper.

## Contents

    figures/       Figure_1..4.png, Figure_S1..S6.png   400 dpi, manuscript numbering
    tables/        tableS1..S14_*.csv                   the fourteen supplementary tables
    data/          the deposited analysis inputs: the sample-by-virus detection table
                   for the primary analysis, the same table recomputed under each of
                   the three alternative read-processing conditions and against each
                   expanded reference, the run accession list, and four per-analysis
                   inclusion manifests
    source_data/_all/   one flat directory holding every per-observation table a figure
                   panel or a reported statistic is drawn from. There is one copy of each
                   file; the per-figure subdirectories of earlier versions were removed
                   because they had begun to diverge from this directory.
    scripts/       analysis generators and figure builders

## Figure numbering

Figure files in `figures/` use the manuscript's numbering, and each builder writes that file directly:

| Manuscript | Builder | Writes |
|---|---|---|
| Figure 1 | build_Figure_1.py | `figures/Figure_1.png` |
| Figure 2 | build_Figure_2.py | `figures/Figure_2.png` |
| Figure 3 | build_Figure_3.py | `figures/Figure_3.png` |
| Figure 4 | build_Figure_4.py | `figures/Figure_4.png` |
| Figure S1 | build_Figure_S1.py | `figures/Figure_S1.png` |
| Figure S2 | build_Figure_S2.py | `figures/Figure_S2.png` |
| Figure S3 | build_Figure_S3.py | `figures/Figure_S3.png` |
| Figure S4 | build_Figure_S4.py | `figures/Figure_S4.png` |
| Figure S5 | build_Figure_S5.py | `figures/Figure_S5.png` |

## Reproducing the reported analyses

These entry points regenerate the reported results from the deposited data. They need only
numpy, pandas and scipy, and no cluster or raw reads. These entry points contain no absolute
or account-specific paths; other scripts in `scripts/` are the cluster jobs that produced the
inputs and do carry the paths of the machine they ran on. Run them from the
package root. The first four write back into `tables/` or `source_data/_all/`, reproducing
the files already shipped; the last two take an explicit package path and write into the
current directory, so run them in a scratch directory to compare against the deposit.

    python3 scripts/C1_sharing_excess.py .            # own-mother sharing excess: observed,
                                                      #   permutation null, rarefaction, on the
                                                      #   32-mother panel, plus the 43-mother
                                                      #   sensitivity analysis
                                                      #   -> source_data/_all/sharing_per_family.csv
                                                      #      source_data/_all/sharing_excess.json
    python3 scripts/F1_lofo_prevalence.py .           # leave-out prevalence variants
                                                      #   -> source_data/_all/lofo_prevalence_030.csv
    python3 scripts/p18_inclusion_floor.py .          # minimum-detection-floor sweep, Table S9
                                                      #   -> tables/tableS9_inclusion_floor.csv
    python3 scripts/p18_breadth_sweep.py .            # coverage-breadth sweep, Table S2
                                                      #   -> tables/tableS2_breadth_sweep.csv
    python3 scripts/build_consensus_family_inference.py source_data/_all
                                                      # family-level consensus inference
                                                      #   -> source_data/_all/strain_family_level.csv
                                                      #      source_data/_all/strain_family_summary.json
                                                      #      source_data/_all/strain_family_null.csv

The two sensitivity analyses added during revision read the deposited detection tables
through a `--from-csv` mode. Both take the package root and an optional bootstrap draw
count (default 2,000), and write into the working directory:

    mkdir -p /tmp/repro && cd /tmp/repro

    python3 /path/to/package/scripts/I2_reference_impact.py \
            --from-csv /path/to/package 2000
        inputs   data/sample_by_votu_detections.csv.gz
                 data/detections_novel_disc64.csv.gz
                 data/detections_novel_all102.csv.gz
                 data/manifest_mother_child_matching.csv
                 data/run_accessions.csv
                 tables/tableS13_profile_status.csv
        outputs  tableS11_reference_impact.csv
                 tableS12_novel_spread.csv
                 reference_impact_meta.json

    python3 /path/to/package/scripts/H3_processing_paired.py \
            --from-csv /path/to/package 2000
        inputs   data/sample_by_votu_detections.csv.gz
                 data/detections_fastp.csv.gz
                 data/detections_strict_score.csv.gz
                 data/detections_mapq10.csv.gz
                 data/manifest_mother_child_matching.csv
                 data/run_accessions.csv
                 tables/tableS13_profile_status.csv
        outputs  tableS13_paired.csv
                 tableS13_run_level_audit.csv
                 tableS13_maternal_inputs.csv
                 tableS13_profile_status.csv
                 processing_paired_meta.json

Both modes apply the same eligibility rules, comparison groups and bootstrap settings as
the cluster runs. The deposited status records are what separates a run that profiled and
detected nothing from a run with no profile, which the detection tables alone cannot show.
Regenerating from the deposit reproduces every shipped value, with one exception:
`novel_in_reference` in `tableS12_novel_spread.csv` counts entries present in the expanded
reference, including those detected in no run, and those entries appear in no detection
table. That column is therefore left blank under `--from-csv` and is filled only when the
script is run against the reference's own identifier list.

Figure builders read only from `source_data/_all/` and `tables/`, and need matplotlib in
addition. Run from the package root:

    python3 scripts/build_Figure_3.py

## Scripts that need inputs not deposited here

Three analyses start from per-position consensus calls or from raw alignment output, which
are far too large to deposit and were deleted as each sample finished:

    scripts/G1_multiallelic_clustering.py <consensus_dir> <cohort_metadata.tsv>
    scripts/H1_processing_sensitivity.py <work_dir> <cohort_metadata.tsv>
    scripts/E4_strain_compare.py, scripts/E5_polymorphic.py

Their outputs are deposited in `source_data/_all/` so every reported number can be checked
without rerunning them. Regenerating the inputs requires downloading the cohort from the
archive and re-running the profiling pipeline described in Methods.

## Data sources

All three layers are public. The catalogue-level analyses use the Unified Human Gut Virome
release; the twin cohort is PRJEB9818 (virus-like-particle libraries); the mother-infant
cohort is PRJNA475246, re-quantified here from raw reads.

## Analysis units

Inference units differ by analysis and are enumerated in `tables/tableS10_analysis_sets.csv`.
The headline quantities:

- closed-set matching: 125 child samples from 32 families, 32 candidate mothers; the true
  mother ranks first for 67 samples (53.6%), family-level mean 52.0% with a family-clustered
  bootstrap interval of 37.7% to 66.7%
- own-mother sharing excess: +0.158 at the family level on the 32-mother panel, against a
  permuted null of -0.003 with no draw of 2,000 reaching it
- consensus concordance: 79 child samples from 24 families; positive contrast in all 24
  families, +0.216 against a permuted median of -0.009
- circularity control: making the prevalence definition independent of the family being
  scored changes top-one accuracy by at most 2.4 percentage points
  (`tables/tableS5_circularity.csv`)
- read processing: re-quantifying the cohort under adapter and quality trimming, a tightened
  alignment score, or a MAPQ filter moves top-one accuracy by at most 2.8 points; the MAPQ
  filter removes nine tenths of detections (median 79 to 10 per run) and lowers the sharing
  excess from 0.180 to 0.060 while leaving identification nearly intact (`tables/tableS13_paired.csv`)

## Environment

Analysis and figures: Python 3.11, numpy, pandas, scipy, matplotlib. Re-quantification from
raw reads used bowtie2 2.5.5, samtools 1.25, CoverM 0.8.0, fastp 1.4.0 and barrnap 1.10.6.

## Still to be completed by the authors

Nothing in this package infers any of the following; each is marked in the manuscript with
the specific content required.

| Item | Where it belongs | What is required |
|---|---|---|
| Author names and affiliations | title block (no block exists yet) | full name and ORCID of every author, with each author's institutional affiliation |
| Corresponding author | title block | which author, with an institutional email address |
| Author contributions | Declarations | CRediT roles per named author, and who approved the final manuscript |
| Funding | Declarations | each funder with grant or award number and the author supported; whether any funder had a role in design, analysis or the decision to publish; or a statement of no specific funding |
| Competing interests | Declarations | per-author financial and non-financial interests, or a declaration that none exist |
| Code repository | Code availability | repository URL, release tag and commit hash matching this manuscript, and archival DOI if deposited |

## Environment and licence

`environment.yml` pins the interpreter and the four libraries the reproduction entry points
need. `LICENSE` is MIT; the copyright holder is left for the authors to name.

Cluster paths and scheduler accounts in `scripts/` are parameterised as `$WORK`, `$PROJECT`,
`$CONDA_ROOT` and `YOUR_*` scheduler fields; set them for your site before running those jobs.
The reproduction entry points need none of them.

`Supplementary_Data.xlsx` carries all sixteen supplementary tables as one workbook with a
Contents sheet that names the source file behind every sheet. Where a table has more than
one file the sheets are lettered, with the table's own file first: Table S4 is S4a (the
per-stratum accuracies) and S4b (the paired contrasts), and Table S13's four per-run
records are S13a-S13d. The individual CSVs
remain in `tables/` for machine reading.

Each figure is deposited twice: `figures/Figure_N.png` at 400 dpi and `figures/Figure_N.pdf`
as an editable vector file with live text.


## Reproducing the rRNA exclusion test

    python3 scripts/p18_rrna_exclusion.py --from-csv . 1000

Reconstructs the detected sets from `data/sample_by_votu_detections.csv.gz` and
`data/manifest_mother_child_matching.csv`, removes the entries listed in
`data/rrna_flagged_votus.txt`, and rewrites `rrna_exclusion.csv` and `rrna_exclusion.json`
in the working directory. Without `--from-csv` the script expects the raw per-run
profiling output, which is too large to deposit.

## Reproducing the robustness summary

    python3 scripts/p19_robustness_summary.py . 2000 200

Writes `tables/tableS14_robustness_summary.csv`: one row per sensitivity analysis, paired
against the baseline, reporting matching accuracy and own-mother sharing excess separately,
each with a 95% confidence interval that resamples the 32 families rather than the 125 child
samples. The two arguments are the number of bootstrap resamples and, for the two designs
that involve a random choice, the number of realisations behind the point estimate. Rows for
reference expansion and read processing are carried over from `tableS11_reference_impact.csv`
and `tableS13_paired.csv`, which bootstrap families by the same scheme. Runtime is a few
minutes at these settings.

## Reproducing the paired stratum contrasts

    python3 scripts/p20_stratum_paired.py . 2000

Recomputes the per-stratum matching accuracies from the deposited detection table, asserts
that they reproduce `tables/tableS4_stratum_matching.csv`, then adds the paired columns to
that file and writes `tables/tableS4_stratum_contrasts.csv`. The contrasts are computed on
the child samples evaluable in all three strata, so each sample is paired with itself; the
interval resamples families and the test uses the discordant samples only.

## Reproducing the host-composition analysis

    python3 scripts/p21_host_composition.py . 2000

Writes `tables/tableS15_host_composition.csv` and `source_data/_all/host_excess_by_family.csv`:
within the rare prevalence class, the own-minus-unrelated sharing excess for each predicted
bacterial host phylum, with the family as the unit of both the interval and the exact paired
permutation test. `python3 scripts/build_Figure_S6.py` draws Figure S6 from those outputs.

`data/votu_annotation.csv.gz` carries the catalogue's own annotation for the 9,474 vOTUs in the
detection table: predicted host lineage, ICTV and catalogue taxonomy, lifestyle, genome length
and CheckV quality, taken unchanged from
`https://portal.nersc.gov/UHGV/metadata/votus_metadata.tsv`.
