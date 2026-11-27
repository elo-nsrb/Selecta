"""Real-time (streaming replay) enrollment: statistics in the Results and Figure 6B.

Input: data/intermediary_results/real_time_all_points.csv (XGBoost; 10 diseases x 5 folds x 3 strategies x
9 seed runs per cohort size; already trimmed to rounds present in every fold).

- aulc_stats(): AULC from cohort size 50 on the seed-averaged curve of each fold, per-disease relative
  change ((method / baseline) - 1) x 100, disease-paired Wilcoxon, BH across the 6 comparisons.
  -> data/intermediary_results/statistics/cross_task/real_time_aulc_stats_v2.csv
- pointwise_gains(): gains cited in the text (original definition: mean relative improvement across cohort sizes).
- panel_stats(): per-disease values plotted in Figure 6B (mean relative improvement vs uniform across cohort sizes; cohort-size
  reduction at equal AUROC with the S10 definition) with the SD across cohort sizes, and the reduction tests
  (Wilcoxon against 0, BH over the two strategies).
  -> data/intermediary_results/statistics/real_time/real_time_per_disease_fig6B.csv, real_time_reduction_tests.csv

"Random" in the input is the uniform-enrollment baseline.

Usage: python -m paper_figures.online_al
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from .legacy.learning_curves import GAIN_SMOOTHING_SPAN, MIN_ISOTONIC_LEVELS, isotonic_inverse
from .paths import REAL_TIME_POINTS, STATISTICS, CROSS_TASK, ensure

MIN_SAMPLE = 50
METRICS = {"AUROC": "AUROC", "AUPRC": "normalized-AUPRC"}
UNC = "Variable Randomized Uncertainty"
TARGETS = ["SELECTA", UNC]
COMPARISONS = [("SELECTA", "Random"), (UNC, "Random"), ("SELECTA", UNC)]
_trapz = getattr(np, "trapezoid", None) or np.trapz


def load_points():
    return pd.read_csv(REAL_TIME_POINTS)


def aulc_stats(points=None):
    df = load_points() if points is None else points
    df = df[df.cohort_size >= MIN_SAMPLE]
    rows = []
    for (disease, fold, method), g in df.groupby(["disease", "fold", "method"]):
        for label, col in METRICS.items():
            # each fold has 9 runs (3 initialization x 3 passage-order seeds) per cohort size:
            # average them before integrating
            gg = g.dropna(subset=[col]).groupby("cohort_size")[col].mean()
            if len(gg) >= 2:
                x, y = gg.index.values, gg.values
                rows.append({"disease": disease, "fold": fold, "method": method, "metric": label,
                             "aulc": _trapz(y, x) / (x.max() - x.min())})
    aulc = pd.DataFrame(rows).groupby(["disease", "method", "metric"])["aulc"].mean().reset_index()
    stats = []
    for label in METRICS:
        piv = aulc[aulc.metric == label].pivot(index="disease", columns="method", values="aulc")
        for a, b in COMPARISONS:
            p = piv[[a, b]].dropna()
            rel = (p[a] / p[b] - 1) * 100
            stats.append({"metric": label, "comparison": f"{a} vs {b}", "n_diseases": len(p),
                          "mean_relative_change_pct": rel.mean(), "n_diseases_higher": int((rel > 0).sum()),
                          "p_raw": wilcoxon(p[a], p[b]).pvalue})
    stats = pd.DataFrame(stats)
    stats["p_adj"] = multipletests(stats.p_raw, method="fdr_bh")[1]
    ensure(CROSS_TASK)
    stats.to_csv(CROSS_TASK / "real_time_aulc_stats_v2.csv", index=False)
    return stats


def _smooth(curve, col, span=GAIN_SMOOTHING_SPAN):
    """EWMA-smooth one (cohort_size, col) curve -- same transform as
    legacy.learning_curves._smooth_curves / PlotResults._smooth_curves, adapted to this
    module's "cohort_size" column name instead of "Number of samples"."""
    c = curve.sort_values("cohort_size").copy()
    c[col] = c[col].ewm(span=span, adjust=False).mean()
    return c


def _reduction_grid(cu, cs):
    """S10 definition on two (size, AUROC) curves, both passed through _smooth (span GAIN_SMOOTHING_SPAN = 1, i.e. the raw fold-pooled curves, as stated in the Methods): the per-grid-point
    reduction array (mean/SD of this array are the point estimate/error bar), or None when either
    isotonic fit is flat."""
    fu, lu = isotonic_inverse(cu.AUROC.values, cu.cohort_size.values)
    fs, ls = isotonic_inverse(cs.AUROC.values, cs.cohort_size.values)
    if min(lu, ls) < MIN_ISOTONIC_LEVELS:
        return None
    lo, hi = max(cu.AUROC.min(), cs.AUROC.min()), min(cu.AUROC.max(), cs.AUROC.max())
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 50)
    return (fu(grid) - fs(grid)) * 100 / fu(grid)


def panel_stats(points=None):
    df = load_points() if points is None else points
    df = df[(df.cohort_size >= MIN_SAMPLE) & df.method.isin(TARGETS + ["Random"])]
    rows = []
    for disease, d in df.groupby("disease"):
        # Fold-pooled curve per method, passed through _smooth with GAIN_SMOOTHING_SPAN = 1 (raw curves) like every other gain/reduction
        # panel (PlotResults.plot_mean_performance / plot_cohort_reduction_for_same_performance):
        # mean and SD both come from grid points of this one curve, not from a
        # per-fold spread -- fold-based SD (n=5) was tried and rejected (see Fig2E/stanford
        # neonatal discussion) as unrealistically noisy for small/variable-prevalence diseases.
        mean_curve = {m: g.groupby("cohort_size")[["AUROC", "normalized-AUPRC"]].mean().reset_index()
                      for m, g in d.groupby("method")}
        smooth_curve = {m: _smooth(_smooth(c, "AUROC"), "normalized-AUPRC") for m, c in mean_curve.items()}
        for t in TARGETS:
            ct, cr = smooth_curve[t], smooth_curve["Random"]
            m = ct.merge(cr, on="cohort_size", suffixes=("", "_r"))
            for col, name in (("AUROC", "AUROC"), ("normalized-AUPRC", "AUPRC")):
                ratio = (m[col] - m[f"{col}_r"]) / m[f"{col}_r"] * 100
                rows.append({"disease": disease, "target": t, "quantity": name,
                             "mean": ratio.mean(), "sd": ratio.std(ddof=1)})
            grid = _reduction_grid(smooth_curve["Random"], smooth_curve[t])
            rows.append({"disease": disease, "target": t, "quantity": "reduction",
                         "mean": np.mean(grid) if grid is not None else np.nan,
                         "sd": np.std(grid, ddof=1) if grid is not None else np.nan})
    per = pd.DataFrame(rows)
    out = STATISTICS / "real_time"
    ensure(out)
    per.to_csv(out / "real_time_per_disease_fig6B.csv", index=False)
    tests = []
    for t in TARGETS:
        v = per[(per.target == t) & (per.quantity == "reduction")]["mean"].dropna()
        tests.append({"target": t, "n_diseases": len(v), "mean_reduction": v.mean(), "n_positive": int((v > 0).sum()),
                      "p_raw": wilcoxon(v).pvalue})
    tests = pd.DataFrame(tests)
    tests["p_adj"] = multipletests(tests.p_raw, method="fdr_bh")[1]
    tests.to_csv(out / "real_time_reduction_tests.csv", index=False)
    return per, tests


def pointwise_gains(points=None):
    """Original gain definition for the text: per disease, mean over cohort sizes (>= 50) of
    (method / baseline - 1) x 100 on the fold- and seed-averaged raw curve; then mean across diseases, and a
    Wilcoxon signed-rank test of the per-disease gains against 0 (BH across the six comparisons).
    -> data/intermediary_results/statistics/cross_task/real_time_pointwise_gains.csv"""
    df = load_points() if points is None else points
    df = df[df.cohort_size >= MIN_SAMPLE]
    curves = df.groupby(["disease", "method", "cohort_size"])[list(METRICS.values())].mean().reset_index()
    rows = []
    for label, col in METRICS.items():
        piv = curves.pivot_table(index=["disease", "cohort_size"], columns="method", values=col)
        for a, b in COMPARISONS:
            rel = ((piv[a] / piv[b] - 1) * 100).dropna().groupby(level="disease").mean()
            rows.append({"metric": label, "comparison": f"{a} vs {b}", "n_diseases": len(rel),
                         "mean_gain_pct": rel.mean(), "sd_across_diseases": rel.std(ddof=1),
                         "n_diseases_higher": int((rel > 0).sum()), "p_raw": wilcoxon(rel).pvalue})
    out = pd.DataFrame(rows)
    out["p_adj"] = multipletests(out.p_raw, method="fdr_bh")[1]
    ensure(CROSS_TASK)
    out.to_csv(CROSS_TASK / "real_time_pointwise_gains.csv", index=False)
    return out


def run():
    points = load_points()
    print(aulc_stats(points).round(4).to_string(index=False))
    print(pointwise_gains(points).round(4).to_string(index=False))
    per, tests = panel_stats(points)
    print(per.groupby(["quantity", "target"])["mean"].mean().round(2))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
