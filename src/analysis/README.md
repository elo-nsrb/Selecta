# Analysis notebooks

One notebook per analysis behind the paper's figures, numbered in the order the analyses appear in the
manuscript. Each notebook holds the code of its analysis (the parts that need the run results and the
statistics) and ends with a **Figures** section, one cell per panel, that runs from the intermediate results
only. Every panel is saved as SVG, PDF and PNG in `figures/`.

Run the notebooks from this folder (`src/analysis/`); all paths are relative. Run results are read from
`../../experiments/`, learning-curve caches from `../../data/`, and intermediate results from
`../../data/intermediary_results/` (not in git).

| Notebook | What it does | Figures and tables |
|---|---|---|
| `00_SELECTA_on_toy_data` | The selection code (`src/strategy/selecta.py`) on a synthetic cohort; no patient data | – |
| `01_MOTOR_embeddings_UK_Biobank` | MOTOR embeddings of the UK Biobank EHR, UMAPs, cohort description | Fig 1, Supp Fig S1 |
| `02_MOTOR_embeddings_Stanford_neonatal` | MOTOR embeddings of the Stanford mother–infant EHR | Fig 1 |
| `03_learning_curves_gains_and_cohort_reduction` | Learning curves, gains over uniform sampling and cohort-size reduction, every setting | Fig 2A, 2C, 2D, 3; Supp Figs S3, S10–S18; Supp Tables S1–S10 |
| `04_clinical_coverage` | Coverage of the embedding space by SELECTA and uniform cohorts | Fig 2F; Supp Fig S7A |
| `05_ablation_SELECTA_components` | Designs with one component changed (ranking, clustering, k-means); case vs control selection | Supp Figs S7C–D, S8 |
| `06_baselines_and_age_sex_stratified` | SELECTA vs the seven baselines; the age-decile × sex stratified design; smoothing sensitivity | Fig 2B, 3 (last column), 4B; Supp Figs S6, S10–S16 |
| `07_raw_EHR_features_vs_MOTOR_embeddings` | Downstream models on raw OMOP counts vs MOTOR embeddings | Fig 2H; Supp Fig S7B |
| `08_what_explains_the_gain` | Coverage advantage, prevalence and separability vs the size of the gain | Supp Fig S9 |
| `09_full_cohort_ceiling` | Models trained on the full cohort; share of its performance reached with ≤ 500 individuals | Fig 2G; Supp Figs S4, S10–S16 |
| `10_performance_in_women` | Female subgroup of the diagnosis test set; sex and age of the selected cohorts | Fig 2E; Supp Fig S5 |
| `11_interpretability` | XGBoost SHAP values and EN coefficients, SELECTA vs uniform models | Fig 4C–H |
| `12_known_biological_associations` | Disease–protein associations (LLM consensus, Open Targets), top biomarkers | Fig 5; Supp Fig S19 |
| `13_real_time_enrollment` | Replay of prospective enrollment | Fig 6B; Supp Figs S20, S21 |
| `20_assemble_main_figures` | Places the panels into the figure layouts | Figs 1–6 |

Code shared by the notebooks is in `paper_figures/` (paths, panel drawing, statistics).
`python -m paper_figures all` recomputes the statistics and tables from the learning-curve caches and the
intermediate results.

## Statistical conventions

- Disease is the unit of analysis.
- Learning curves are averaged over the five folds, trimmed to the cohort sizes reached by every fold, and
  used over 50 < N ≤ 500.
- **Gain** of SELECTA over a baseline, per disease: the mean over cohort sizes of
  ((SELECTA / baseline) − 1) × 100, on the **raw** fold-averaged curves (`GAIN_SMOOTHING_SPAN = 1`).
  Per-disease error bars are the SD across cohort sizes.
- Comparisons with a baseline: Wilcoxon signed-rank test of the per-disease gains against 0,
  Benjamini–Hochberg-adjusted across the seven baselines (`paper_figures/baseline_comparison.py`). Every other
  family of tests is Benjamini–Hochberg-adjusted across its own tests (`paper_figures/multiplicity.py`).
- Sensitivity analysis (Supp Table S11): linear mixed model on fold-level gains, random intercept per disease.
- The ablation (Supp Fig S8) uses the same per-disease gain and cohort-size reduction as the baselines.
- Cohort-size reduction is computed at equal AUROC on the raw curves (isotonic fits).
- The EWMA smoothing (span 10) is used only to draw the learning curves.
