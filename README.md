# SELECTA

SELECTA selects which patients to profile with an omics assay under a fixed budget. It encodes each patient's
electronic health record (EHR) with a foundation model (MOTOR), clusters cases and controls into clinical
subgroups, and selects patients one subgroup at a time so that the cohort covers the clinical diversity of the
population. This repository contains the code of the method, the experiment runner, and the analyses behind the
figures and tables of the paper.

## Repository layout

| Path | Content |
|---|---|
| `src/strategy/` | Selection strategies: SELECTA (`selecta.py`), its ablation variants (`selecta_random.py`, `kmeans_coverage.py`) and the active-learning baselines (uniform sampling, entropy, BADGE, coreset/k-center) |
| `src/dataset/`, `src/model/`, `src/exp/` | Data loading, the MLP prediction model and the training loop (EN and XGBoost models: `src/analysis/runMLModels.py`) |
| `src/runner_loop.py`, `src/job_runner_loop*.sh` | Active-learning runner and job scripts |
| `src/preprocessing/` | Dataset construction (UK Biobank proteomics and metabolomics, Stanford mother–infant cohort) |
| `src/analysis/` | One notebook per analysis of the paper (`00`–`13`), figure assembly (`20`), shared code in `paper_figures/`; see `src/analysis/README.md` |
| `experiments/` | Example experiment configurations (`config.yml`); run outputs are not versioned |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync --frozen
```

To try SELECTA without patient data, run `src/analysis/00_SELECTA_on_toy_data.ipynb`, which applies the selection
code to a synthetic cohort.

## Running experiments

```bash
sh src/job_runner_loop.sh \
    -c <config_dir> \
    -b <case_budget> \
    -s <strategies> \
    -d <device> \
    -r <seed>
```

| Flag | Description | Default |
|------|-------------|---------|
| `-c` | Experiment folder (must contain `config.yml`) | *(required)* |
| `-b` | Budget: number of rounds from `0` to `budget` | `250` |
| `-s` | Comma-separated selection strategies, e.g. `SELECTA,RANDOM,UNCERTAINTY` | `SELECTA` |
| `-d` | GPU ID | `0` |
| `-r` | Random seed | `2` |

Example:

```bash
sh src/job_runner_loop.sh -c experiments/diagnosis/all_heart_disease -b 250 -s SELECTA -d 0 -r 1
```

Each strategy is run independently with the same configuration, budget, seed and device. The paths to the input
data in the `config.yml` files point to the location of the data on the authors' server and must be adapted.

## Reproducing the analyses

The notebooks in `src/analysis/` are run from that folder. Each ends with a **Figures** section that redraws
every panel from the intermediate results (`data/intermediary_results/`); the statistics and supplementary tables
are recomputed with `python -m paper_figures all`. Smoothing (exponentially weighted moving average, span 10) is
used only to draw learning curves; every statistic is computed on the raw fold-averaged curves.

Notebooks are provided without their outputs, and paths to the input data are written as `/path/to/data_root`, to
be replaced by the location of the data.

## Data availability

The analyses use individual-level data that cannot be shared in this repository: UK Biobank EHR, proteomics and
metabolomics (available to approved researchers through the UK Biobank Access Management System) and the
Stanford mother–infant EHR and newborn-screening metabolite data (restricted access). No patient-level data,
derived data or experiment outputs are included.

## Citation

If you use this code, please cite the associated paper:

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO}
}
```

## License

MIT; see [LICENSE](LICENSE).
