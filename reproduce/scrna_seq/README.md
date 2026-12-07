# Single-cell benchmark

Compare **z-aggregate, VIPER, ULM, zscore, AUCell(+), and AUCell(-)** using
CausalPath priors and UNIFORM weights. Separate analyses compare z-aggregate
priors and weights.

## Setup and inputs

From the repository root, install the locked reproduction environment:

```bash
uv sync --locked
```

The locked environment includes pySCENIC for both CausalPath AUCell scoring and
the paper's SCENIC comparison. The benchmark uses the shared networks in
the root [`priors/`](../../priors/) directory and the TF-selection tables in
[`common_tfs/`](common_tfs/). No precomputed scores, archives, inference
outputs, or result tables are required.

Missing H5ADs are downloaded from [scPerturb, Zenodo record
13350497](https://zenodo.org/records/13350497). New dataset downloads are checked
against the record's published checksums before installation.
The 13 dataset names and four SCENIC resources are listed explicitly in
`scripts/download_inputs.py`.

Generate all main benchmark scores from the repository root:

```bash
uv run --locked python reproduce/scrna_seq/scripts/run_methods.py
```

The script uses the hardcoded dataset list and scoring settings. Existing score
files are retained; delete a score file to regenerate it. The only option is
`--stages`, used by the notebook to run each scoring section separately.
For example, `--stages aucell` generates only AUCell scores from expression and
the CausalPath prior.

### AUCell generation

- Apply shared adaptive QC, normalize each retained cell to 10,000 total counts,
  and apply `log1p`, without gene scaling.
- Intersect CausalPath targets with the retained expression genes. Split edges
  by interaction sign and require at least five distinct targets per TF **within
  each sign-specific set**. Give every target weight 1.
- Run pySCENIC AUCell with `auc_threshold=0.05`, `noweights=True`,
  `normalize=False`, seed 42, and one worker. All retained expression genes form
  the ranking universe, including genes outside the prior.
- Write positive-target AUCs as `AUCELL_positive`; negate negative-target AUCs
  once when writing `AUCELL_negative`, so both outputs have an activation-oriented
  sign. The latter file contains non-positive values.
- Process 1,000 cells per batch to limit dense expression/ranking memory.
  The fixed seed 42 is reused for each batch. Scores have cells as rows and TFs as
  columns. TFs without qualifying target sets have no column; an entirely empty
  sign-specific network produces a zero-column Parquet retaining cell IDs.

These settings define the regenerated scores. Numerical equivalence to the
previously supplied AUCell files has not been established.

## Run

Use the project Python environment and set the notebook working directory to
`reproduce/scrna_seq/`. Run notebooks in order:

| Notebook | Action |
| --- | --- |
| `01_run_methods.ipynb` | Download H5AD datasets and generate the main benchmark scores |
| `02_mwu_delong.ipynb` | Run method, weight, and prior comparisons |
| `03_roc_plots.ipynb` | Plot ROC curves and save metrics |
| `04_significance_summary_plots.ipynb` | Plot methods UpSet/counts and weight/prior Venn diagrams |
| `05_create_supplementary_files.ipynb` | Export supplementary tables |
| `06_scenic_pipeline.ipynb` | Infer SCENIC regulons, generate comparison scores, and run MWU/DeLong and ROC analyses |

Notebook 01 downloads the H5AD datasets and runs the main scoring stages.
Notebook 06 downloads the SCENIC reference files when it needs to run inference.
Existing inputs and generated scores are retained. Rerun 02–05 after updating
the main benchmark scores and rerun 06 after updating SCENIC inputs or scores.

Method-analysis scripts accept `--datasets NAME [NAME ...]`.
Restricted analyses replace their output tables with the selected datasets.

## Outputs

```text
scores/<dataset>/                    score Parquets
results/methods_comparison/          method statistics/ and roc/
results/priors_comparison/           prior statistics/ and roc/
results/weights_comparison/          weight statistics/ and roc/
results/weights_uniform_vs_*/        pairwise weight statistics/
results/significance_summary_plots/  UpSet, count, and Venn SVGs
results/supplementary/               comparison tables
```

## Evaluation

- MWU uses each method's finite scores, with at least two cells per class.
  BH correction is within dataset and method at alpha 0.1.
- DeLong ranks methods on shared finite cells and requires the winner to pass
  its MWU/BH gate. If both leaders are AUCell variants, the comparator is the
  best non-AUCell method. BH correction is within dataset at alpha 0.1.
- ROC uses shared finite cells among included methods. Missing coverage is
  reported, not counted as a loss.

These are cell-level comparisons of inferred scores, not biological-replicate
analyses. MWU and paired AUROCs can use different cells. Selected DeLong tests
do not establish overall method superiority.

## SCENIC workflow

Run all cells in `06_scenic_pipeline.ipynb` to reproduce the paper's SCENIC
comparison. The same workflow can run from the repository root:

```bash
uv run --locked python reproduce/scrna_seq/scripts/scenic/run_scenic.py
uv run --locked python reproduce/scrna_seq/scripts/scenic/scenic_mwu_delong.py
uv run --locked python reproduce/scrna_seq/scripts/scenic/scenic_roc.py
```

The score script downloads missing H5AD datasets from scPerturb. During
inference, it downloads the human hg38 TF list, both v10 cisTarget ranking
databases, and motif annotations from the official
[Aerts lab resources](https://resources.aertslab.org/cistarget/). New ranking
database downloads are verified against their SHA-1 digests. Existing local
inputs are reused.

Together, these scripts infer activating and repressing regulons, generate all
five score matrices, run MWU/DeLong comparisons, and generate ROC plots:

| Score ID | Generation |
| --- | --- |
| `SCENIC_default` | AUCell on the inferred regulons |
| `SCENIC_modif-1` | z-aggregate on activating-only SCENIC edges, with inferred weights |
| `SCENIC_modif-2` | z-aggregate on activating and repressing SCENIC edges, with inferred weights |
| `z-aggregate_ensemble_UNIFORM` | z-aggregate on the bundled ensemble prior, with uniform weights |
| `z-aggregate_ensemble_CORRELATION` | z-aggregate on the bundled ensemble prior, with correlation weights |

SCENIC uses unscaled, normalized/log-transformed expression; z-aggregate uses
scaled expression. SCENIC comparison analyses select the `TF(+)` AUCell columns.
The five datasets, four comparisons, and output paths are fixed in
`scripts/scenic/scenic_common.py`. Inference uses seed 42 and one worker.
Notebook 06 directly calls `run_scenic.py`, `scenic_mwu_delong.py`, and
`scenic_roc.py` in separate cells.

Existing outputs are kept. Delete the default score or signed prior to rerun
inference. When inference runs, both derived SCENIC score variants are refreshed;
existing ensemble-based scores are retained. Comparison configurations without
five usable targets produce a zero-column score table and are omitted from tests.
`run_scenic.py` processes all five datasets by default. Pass `--dataset PATH`
to rerun inference and generate comparison scores for one dataset. Resources
and settings are fixed in the code.

`results/scenic/inference/<dataset>/` contains `adjacencies.tsv`,
`regulons.pkl`, and `scenic_prior.tsv`. Scores go to `scores/<dataset>/`.
Comparison statistics and plots go to
`results/scenic/SCENIC_default_vs_<comparison>/{statistics,roc}/`.
