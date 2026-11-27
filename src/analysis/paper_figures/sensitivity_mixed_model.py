"""Sensitivity analysis for the baseline comparisons: linear mixed model on fold-level % gains of SELECTA over each
baseline (per fold: mean over cohort sizes of (SELECTA / baseline - 1) x 100 on that fold's curve, the definition
of the main test), random intercept per disease/condition, H0: fixed intercept = 0 (Wald z). Uses every fold (5 per
condition) instead of one value per condition, while modelling the correlation of folds within a condition. BH
with the same primary/secondary scheme as the main test (paper_figures/multiplicity.py). Needs outputs of baseline_comparison.

Usage: python -m paper_figures.sensitivity_mixed_model
Writes data/intermediary_results/statistics/cross_task/mixed_model_sensitivity.csv.
"""
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .multiplicity import adjust_benchmark
from .baseline_comparison import BASELINES, NAME_MAP, STRATIFIED_FILES
from .legacy.learning_curves import trim_to_rounds_in_all_folds
from .paths import INTERMEDIARY, DISEASE_RENAME, LEGACY_RENAME, STATISTICS, SETTINGS, CROSS_TASK, ensure, load_cache

warnings.filterwarnings("ignore")
ensure(CROSS_TASK)
OUT = CROSS_TASK / "mixed_model_sensitivity.csv"
MODEL = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}


def fold_curves(setting):
    """Per-fold curves (model, disease, fold, method, metric, n, value): pipeline arms 50 < N <= 500 (trimmed to the
    cohort sizes reached by every fold), age/sex-stratified arm on its own grid."""
    rows = []
    for key, df in load_cache(setting).items():
        if not len(df):
            continue
        df = df.copy()
        df["fold"] = pd.to_numeric(df["fold"].astype(str).str.replace("fold", "", regex=False)).astype(int)
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500)]
        for metric in ("AUROC", "normalized-AUPRC"):
            c = df.groupby(["Disease", "fold", "method", "Number of samples"])[metric].mean().reset_index()
            c.columns = ["disease", "fold", "method", "n", "value"]
            c["model"], c["metric"] = MODEL[key], metric
            rows.append(c)
    strat_path = INTERMEDIARY / STRATIFIED_FILES[setting]
    if os.path.exists(strat_path):
        st = pd.read_csv(strat_path).dropna(subset=["disease", "ml_model"])
        st["fold"] = pd.to_numeric(st["fold"].astype(str).str.replace("fold", "", regex=False)).astype(int)
        st["disease"] = st.disease.replace(NAME_MAP)
        st["normalized-AUPRC"] = st.AUPRC / st.prevalence
        st = st[(st.cohort_size >= 50) & (st.cohort_size <= 500)]
        for metric in ("AUROC", "normalized-AUPRC"):
            c = st.groupby(["ml_model", "disease", "fold", "cohort_size"])[metric].mean().reset_index()
            c.columns = ["model", "disease", "fold", "n", "value"]
            c["method"], c["metric"] = "Stratified", metric
            rows.append(c)
    return pd.concat(rows, ignore_index=True)



res = []
for setting in SETTINGS:
    curves = fold_curves(setting)
    for (model, metric), g in curves.groupby(["model", "metric"]):
        piv = g.pivot_table(index=["disease", "fold", "n"], columns="method", values="value")
        block = []
        for b, label in BASELINES:
            if b not in piv or "SELECTA" not in piv:
                continue
            rel = ((piv["SELECTA"] / piv[b] - 1) * 100).dropna()
            d = rel.groupby(level=["disease", "fold"]).mean().rename("d").reset_index()
            if d.empty:
                continue
            try:
                fit = smf.mixedlm("d ~ 1", d, groups=d["disease"]).fit(reml=True)
                est, p = fit.params["Intercept"], fit.pvalues["Intercept"]
            except Exception:
                est, p = d.d.mean(), np.nan
            block.append({"setting": setting, "model": model, "metric": metric, "baseline": label,
                          "n_conditions": d.disease.nunique(), "n_obs": len(d), "estimate": est, "p_raw": p})
        res.append(pd.DataFrame(block))
res = adjust_benchmark(pd.concat(res, ignore_index=True), ["setting", "metric"])
res.to_csv(OUT, index=False)
w = pd.read_csv(STATISTICS / "baseline_comparison_stats.csv")
m = res.merge(w[["setting", "model", "metric", "baseline", "p_adj"]], on=["setting", "model", "metric", "baseline"],
              suffixes=("_mixed", "_wilcoxon"))
m["sig_mixed"], m["sig_wilcoxon"] = m.p_adj_mixed < 0.05, m.p_adj_wilcoxon < 0.05
print(m.groupby("setting")[["sig_wilcoxon", "sig_mixed"]].sum().astype(int).assign(total=m.groupby("setting").size()))
nn = m[m.setting == "stanford_neonatal"].copy()
nn["metric"] = nn.metric.str.replace("normalized-", "")
print("\nNeonatal, BH-adjusted P: Wilcoxon on per-condition % gains vs mixed model (fold-level % gains, condition random effect)")
print(nn.pivot_table(index=["metric", "baseline"], columns="model", values=["p_adj_wilcoxon", "p_adj_mixed"]).round(3).to_string())
