"""Learning curves, per-disease gains (Tables S9, S11, S13, S15, S17), cohort-size reductions
(S10-S18) and per-setting panels, from the shipped learning-curve results.

Fixes relative to the first submission: fold trimming, flat-curve exclusion, AUROC-only
reduction, raw-curve AULC tests, corrected disease labels. Writes data/intermediary_results/statistics/<setting>/.

Usage: python -m paper_figures.regenerate [setting ...]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.show = lambda *a, **k: plt.close("all")

from .legacy.learning_curves import *  # noqa: E402,F401,F403
from .paths import DISEASE_RENAME, LEGACY_RENAME, STATISTICS, SETTINGS, ensure, load_cache  # noqa: E402


def regenerate(setting):
    data_dict = load_cache(setting)
    for key, df in data_dict.items():
        if len(df):
            df["method"] = df["method"].replace(LEGACY_RENAME)
            df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
            data_dict[key] = trim_to_rounds_in_all_folds(df)

    ensure(STATISTICS / setting)
    outdir = str(STATISTICS / setting) + "/"
    results = plot_learning_curves(data_dict, outdir, metrics_config, method_groups,
                                   filter_samples={"mlp": 50, "xgboost": 50, "en": 50})
    plot_other_figures(outdir, data_dict, results)
    return outdir


if __name__ == "__main__":
    for s in sys.argv[1:] or SETTINGS:
        print(f"=== {s}")
        print("written to", regenerate(s))
