"""Disease-paired AULC tests (SELECTA vs each pipeline baseline) on raw fold-averaged curves,
cohort sizes 50 < N <= 500, BH-corrected within each model x metric. Writes
data/intermediary_results/statistics/<setting>/aulc_tests_raw.csv and aulc_per_disease_raw.csv.

Usage: python -m paper_figures.aulc_tests
"""
import pandas as pd
import statsmodels.stats.multitest as smm
from scipy.stats import wilcoxon

from .legacy.learning_curves import get_aulc, trim_to_rounds_in_all_folds
from .paths import DISEASE_RENAME, LEGACY_RENAME, STATISTICS, SETTINGS, ensure, load_cache

BASELINES = ["Uniform", "Coreset", "Entropy", "PSM-SELECTA", "PSM-Uniform", "Badge"]
MODEL = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}


def run_setting(setting):
    rows, per_disease = [], []
    for key, df in load_cache(setting).items():
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500)]
        for metric in ["AUROC", "normalized-AUPRC"]:
            curves = df.groupby(["method", "Disease", "Number of samples"])[metric].mean().reset_index()
            aulc = {}
            for (method, disease), g in curves.groupby(["method", "Disease"]):
                aulc[(method, disease)] = get_aulc(g["Number of samples"].values, g[metric].values)[1]
            piv = pd.Series(aulc).unstack(0)
            long = piv.stack().rename("norm_aulc").reset_index()
            long.columns = ["disease", "method", "norm_aulc"]
            long["model"], long["metric"] = MODEL[key], metric
            per_disease.append(long)
            tests = []
            for b in BASELINES:
                if b in piv and "SELECTA" in piv:
                    p = piv[["SELECTA", b]].dropna()
                    tests.append({"model": MODEL[key], "metric": metric, "baseline": b, "n_diseases": len(p),
                                  "mean_diff": (p["SELECTA"] - p[b]).mean(),
                                  "p_raw": wilcoxon(p["SELECTA"], p[b]).pvalue})
            if tests:
                t = pd.DataFrame(tests)
                t["p_adj"] = smm.multipletests(t.p_raw, method="fdr_bh")[1]
                rows.append(t)
    out = pd.concat(rows)
    ensure(STATISTICS / setting)
    out.to_csv(STATISTICS / setting / "aulc_tests_raw.csv", index=False)
    pd.concat(per_disease).to_csv(STATISTICS / setting / "aulc_per_disease_raw.csv", index=False)
    return out


def run(settings=SETTINGS):
    for setting in settings:
        out = run_setting(setting)
        print(f"=== {setting}")
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
