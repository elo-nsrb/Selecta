"""Sensitivity of the main results to smoothing the learning curves.

Same inputs and definitions as the manuscript (fold-averaged curves, trimmed to rounds present in every
fold, cohort sizes 50 < N <= 500), computed twice: on the raw curves (as reported) and on the
EWMA-smoothed curves used for display (pandas ewm(span=10, adjust=False) over cohort size, as in
legacy.plot_functions.get_smooth). Per setting x model, SELECTA vs uniform: AUROC/AUPRC gain (%),
AULC Wilcoxon P (unadjusted), cohort-size reduction at equal AUROC (S10 definition).

Usage: python -m paper_figures.sensitivity_smoothing
Writes data/intermediary_results/statistics/cross_task/smoothing_sensitivity.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .legacy.learning_curves import MIN_ISOTONIC_LEVELS, get_aulc, isotonic_inverse, trim_to_rounds_in_all_folds
from .paths import DISEASE_RENAME, LEGACY_RENAME, SETTINGS, CROSS_TASK, ensure, load_cache

MODEL = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}
ensure(CROSS_TASK)
OUT = CROSS_TASK / "smoothing_sensitivity.csv"


def curves(df, metric, smooth):
    c = (df.groupby(["method", "Disease", "Number of samples"])[metric].mean().reset_index()
         .sort_values(["method", "Disease", "Number of samples"]))
    if smooth:
        c[metric] = c.groupby(["method", "Disease"])[metric].transform(lambda s: s.ewm(span=10, adjust=False).mean())
    return c[(c["Number of samples"] > 50) & (c["Number of samples"] <= 500)]


def reduction(u, s):
    fu, lu = isotonic_inverse(u.AUROC.values, u["Number of samples"].values)
    fs, ls = isotonic_inverse(s.AUROC.values, s["Number of samples"].values)
    if min(lu, ls) < MIN_ISOTONIC_LEVELS:
        return np.nan
    lo, hi = max(u.AUROC.min(), s.AUROC.min()), min(u.AUROC.max(), s.AUROC.max())
    if hi <= lo:
        return np.nan
    g = np.linspace(lo, hi, 50)
    return np.mean((fu(g) - fs(g)) * 100 / fu(g))


rows = []
for setting, cache in SETTINGS.items():
    dd = load_cache(setting)
    for key, df in dd.items():
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[df.method.isin(["SELECTA", "Uniform"])]
        for smooth in (False, True):
            r = {"setting": setting, "model": MODEL[key], "curves": "smoothed" if smooth else "raw"}
            for metric, tag in (("AUROC", "AUROC"), ("normalized-AUPRC", "AUPRC")):
                c = curves(df, metric, smooth)
                w = c.pivot_table(index=["Disease", "Number of samples"], columns="method", values=metric).dropna()
                gain = ((w.SELECTA / w.Uniform - 1) * 100).groupby(level=0).mean()
                aulc = {(m, d): get_aulc(g["Number of samples"].values, g[metric].values)[1]
                        for (m, d), g in c.groupby(["method", "Disease"])}
                a = pd.Series(aulc).unstack(0).dropna()
                r[f"{tag}_gain_pct"] = gain.mean()
                r[f"{tag}_aulc_P"] = wilcoxon(a.SELECTA, a.Uniform).pvalue
                r[f"{tag}_n_up"] = int((a.SELECTA > a.Uniform).sum())
                if metric == "AUROC":
                    red = [reduction(c[(c.method == "Uniform") & (c.Disease == d)], c[(c.method == "SELECTA") & (c.Disease == d)])
                           for d in sorted(c.Disease.unique())]
                    r["reduction_pct"] = np.nanmean(red)
                    r["n_flat_excluded"] = int(np.isnan(red).sum())
                    r["n_diseases"] = len(red)
            rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(out.round(4).to_string(index=False))
