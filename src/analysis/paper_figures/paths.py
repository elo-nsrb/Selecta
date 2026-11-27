"""Locations used by the analysis notebooks and the shared code in src/analysis/.

| What | Where |
|---|---|
| learning-curve caches (one per task, joblib, key ``data_dict``) | ``data/<cache>`` |
| intermediate results reused by several analyses (CSV) | ``data/intermediary_results/`` |
| statistics of the learning curves (per task) | ``data/intermediary_results/statistics/<task>/`` |
| statistics across tasks (real time, sensitivity) | ``data/intermediary_results/statistics/cross_task/`` |
| figure panels (SVG, PDF, PNG) and the Supplementary Tables workbook | ``src/analysis/figures/`` |
| Supplementary Tables template | ``src/analysis/templates/Supplementary_tables_template.xlsx`` |
| run results and input data (raw runs, embeddings, omics, LLM scores) | ``experiments/`` |

``data/`` and ``src/analysis/figures/`` are not tracked by git.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]          # the SELECTA repository
ANALYSIS = ROOT / "src" / "analysis"


def _dir(env, default):
    return Path(os.environ.get(env) or default)


DATA = _dir("SELECTA_DATA_DIR", ROOT / "data")                               # learning-curve caches (joblib)
INTERMEDIARY = _dir("SELECTA_INTERMEDIARY_DIR", DATA / "intermediary_results")  # CSVs reused across analyses
STATISTICS = INTERMEDIARY / "statistics"                                      # per-task learning-curve statistics
OUT = STATISTICS
CROSS_TASK = STATISTICS / "cross_task"                                        # statistics across tasks
FIGURES = _dir("SELECTA_FIGURES_DIR", ANALYSIS / "figures")                   # every figure panel, one folder
TABLES = FIGURES                                                              # Supplementary Tables workbook
TABLE_TEMPLATE = ANALYSIS / "templates" / "Supplementary_tables_template.xlsx"
REAL_TIME_POINTS = INTERMEDIARY / "real_time_all_points.csv"                  # real-time replay results

# task settings: name -> cache file in data/
SETTINGS = {
    "diagnosis": "diagnosis_most_prevalent_one_modality",
    "prognosis_proteomics": "prognosis_most_prevalent_one_modality",
    "prognosis_metabolomics": "prognosis_metabo_most_prevalent_one_modality",
    "stanford_neonatal": "prognosis_most_prevalent_one_modality_stanford_metabolites",
    "multimodal": "prognosis_most_prevalent_multi",
}
MODELS = ("mlp", "xgboost", "en")

# method labels stored by older runs -> labels used in the paper
LEGACY_RENAME = {
    "Random": "Uniform",
    "PSM (Random)": "PSM-Uniform",
    "PSM (SELECTA)": "PSM-SELECTA",
    "SELECTA-Random": "SELECTA-Uniform",
    "Random-SELECTA": "Uniform-SELECTA",
}
# some MLP results were saved with abbreviated disease names; use the full names everywhere
DISEASE_RENAME = {"IHD": "All ischemic heart disease", "RA": "Rheumatoid arthritis"}

_CACHE = {}


def load_cache(setting):
    """Learning-curve results of one setting as {model: DataFrame} (one row per run x round), from
    ``data/<cache>`` (``joblib.load(...)["data_dict"]``, the caches written by notebook 03).

    Text columns are converted to pandas' string dtype. A fresh copy is returned at each call; the file is read
    once per session."""
    if setting not in _CACHE:
        import joblib
        dd = joblib.load(DATA / SETTINGS[setting])["data_dict"]
        _CACHE[setting] = {m: dd[m] for m in MODELS if m in dd}
    out = {}
    for m, df in _CACHE[setting].items():
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("str")
        out[m] = df
    return out


def ensure(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- older file names
OLD_NAME_PREFIXES = [  # names the intermediate files had in analysis_audit/ -> names here
    ("A1_A2_knockout_EN_XGBoost", "ablation_EN_XGBoost_runs"),
    ("A1_A2_EN_XGBoost_", "ablation_EN_XGBoost_"),
    ("A1_EN_XGBoost_coupling_ablation_stats", "ablation_components_EN_XGBoost_stats"),
    ("A2_EN_XGBoost_clusterer_agnostic_stats", "ablation_kmeans_vs_leiden_EN_XGBoost_stats"),
    ("A2_EN_XGBoost_equivalence_TOST", "ablation_kmeans_vs_leiden_EN_XGBoost_equivalence"),
    ("A1_coupling_ablation_stats", "ablation_components_stats"),
    ("A1_cohort_reduction_summary", "ablation_components_cohort_reduction"),
    ("A2_clusterer_agnostic_stats", "ablation_kmeans_vs_leiden_stats"),
    ("A2_equivalence_TOST", "ablation_kmeans_vs_leiden_equivalence"),
    ("A1_A2_", "ablation_"),
    ("A_full_cohort_all_models_all_tasks", "full_cohort_models"),
    ("A_full_cohort_vs_selection", "full_cohort_vs_selection"),
    ("A_pct_full_cohort_by_model_", "full_cohort_pct_by_model_"),
    ("A_pct_of_full_cohort_recovered_", "full_cohort_pct_recovered_"),
    ("B1_merged_coverage_vs_performance", "coverage_vs_gain_per_disease"),
    ("B1_correlation_stats", "coverage_vs_gain_stats"),
    ("B1_", "coverage_vs_gain_"),
    ("B3_knockout_EN_XGBoost", "raw_ehr_vs_motor_EN_XGBoost_runs"),
    ("B3_", "raw_ehr_vs_motor_"),
    ("B4_prevalence_vs_selecta_gain", "prevalence_vs_gain"),
    ("B4_", "prevalence_vs_gain_"),
    ("B5_silhouette_vs_selecta_gain", "separability_vs_gain"),
    ("B5_", "separability_vs_gain_"),
    ("B6_naive_stratified_baseline", "age_sex_stratified_runs"),
    ("B6_all_settings_", "age_sex_stratified_all_tasks_"),
    ("B6_stratified_", "age_sex_stratified_"),
    ("B6_", "age_sex_stratified_"),
    ("fairness_performance_gap", "performance_in_women"),
    ("fairness_demographic_coverage", "selected_demographics"),
    ("fig4_interpretability_pvalues_holm", "interpretability_pvalues_holm"),
    ("df_res_recomputed_", "interpretability_metrics_"),
    ("fig4_fig5_pvalues_buggy_vs_corrected", "interpretability_pvalues_pooled_vs_disease_paired"),
    ("fig5_pvalues_FIXED", "known_associations_pvalues"),
    ("fig5_", "known_associations_"),
    ("online_al_", "real_time_"),
    ("per_run_metrics_", "learning_curves_per_run_"),
    ("main_results_aulc_per_disease", "learning_curves_aulc_per_disease"),
    ("main_results_A3_baseline_stats", "learning_curves_baseline_stats"),
    ("main_results_A6_cohort_reduction", "learning_curves_cohort_reduction"),
    ("coverage_per_disease_fold_", "clinical_coverage_per_disease_fold_"),
    ("intermediate_A1_A2_extension", "cache_ablation_EN_XGBoost"),
    ("intermediate_B3_extension", "cache_raw_ehr_vs_motor_EN_XGBoost"),
    ("intermediate_fairness_performance_mlp", "cache_performance_in_women_MLP"),
    ("intermediate_fairness_performance", "cache_performance_in_women"),
    ("intermediate_full_cohort_all_models", "cache_full_cohort_models"),
    ("intermediate_stratified_baseline_all_settings", "cache_age_sex_stratified_all_tasks"),
    ("intermediate_stratified_baseline", "cache_age_sex_stratified"),
]


def migrate_old_intermediary(old_dir, dry_run=True):
    """Copy the intermediate files of an older layout (``analysis_audit/``) into ``data/intermediary_results/``
    under the names used here. Returns the list of (old, new) names."""
    import shutil
    pairs = []
    for p in sorted(Path(old_dir).iterdir()):
        if p.suffix == ".py" or p.name.startswith((".", "__")):
            continue
        new = p.name
        for a, b in OLD_NAME_PREFIXES:
            if new.startswith(a):
                new = b + new[len(a):]
                break
        pairs.append((p.name, new))
        if not dry_run:
            ensure(INTERMEDIARY)
            dst = INTERMEDIARY / new
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst)
    return pairs


def migrate_old_figure_inputs(old_figures_dir, dry_run=True):
    """Copy the inputs that older notebooks kept in the repository-level ``figures/`` folder (SHAP values and
    feature importances in ``inference_xgboost/`` and ``inference_en/``; Open Targets tables in ``preprocessing/``)
    into ``data/intermediary_results/``. Returns the list of copied folders."""
    import shutil
    done = []
    for sub in ("inference_xgboost", "inference_en", "preprocessing"):
        src = Path(old_figures_dir) / sub
        if src.is_dir():
            done.append(sub)
            if not dry_run:
                shutil.copytree(src, INTERMEDIARY / sub, dirs_exist_ok=True)
    return done
