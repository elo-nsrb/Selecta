"""Baseline comparison per task: per-disease % gain of SELECTA over each baseline (mean, across
cohort sizes, of (SELECTA-baseline)/baseline x 100 on the fold-pooled curve (raw: GAIN_SMOOTHING_SPAN = 1)
-- the same curve prep and point-estimate definition as PlotResults.plot_mean_performance's
uniform-only gain panels), then mean and 95% bootstrap CI of that per-disease value over diseases,
one-sample Wilcoxon signed-rank vs 0 (disease is the unit), BH-adjusted (paper_figures/multiplicity.py: SELECTA vs
uniform across the three models, the six other baselines across themselves within each model x metric); and cohort-size reduction at equal AUROC relative to each baseline (same
same curve, isotonic inversion, S10 definition). Baselines: the six pipeline strategies plus
the age-decile x sex stratified design (data/intermediary_results/age_sex_stratified_*).

Curve prep: fold-pooled per (model, method, disease, Number of samples), raw (GAIN_SMOOTHING_SPAN = 1), trimmed to rounds present in every fold, 50 < N <= 500; stratified arm over
50 <= N <= 500 on its own coarser grid (every 30), raw --
same inputs load_cache(setting) already uses elsewhere in the pipeline. The stratified MLP is a
standalone refit of the Methods MLP, not the joint AL-loop model.

Usage: python -m paper_figures.baseline_comparison
Writes data/intermediary_results/statistics/<setting>/Fig_baseline_comparison.{svg,png,pdf},
data/intermediary_results/statistics/baseline_comparison_stats.csv and reduction_vs_baselines_stats.csv.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.stats.multitest as smm
from scipy.stats import wilcoxon

from .legacy.learning_curves import GAIN_SMOOTHING_SPAN, get_aulc, trim_to_rounds_in_all_folds
from .legacy.style import PALETTE
from .paths import INTERMEDIARY
from .multiplicity import adjust_benchmark
from .paths import DISEASE_RENAME, LEGACY_RENAME, STATISTICS, ensure, load_cache


def _smooth(curves, met, keys, span=GAIN_SMOOTHING_SPAN):
    """EWMA-smooth (span GAIN_SMOOTHING_SPAN; 1 = raw, the paper's setting) each (keys)-group's curve over "n" (cohort size) -- same transform as
    legacy.learning_curves._smooth_curves, so every comparison in this module uses the identical
    curve as the uniform-only gain panels (PlotResults.plot_mean_performance)."""
    if span <= 1:
        return curves
    curves = curves.sort_values(keys + ["n"]).copy()
    curves[met] = curves.groupby(keys)[met].transform(lambda s: s.ewm(span=span, adjust=False).mean())
    return curves


def _pipeline_curves(setting, metric):
    """Fold-pooled, raw (GAIN_SMOOTHING_SPAN = 1) <metric> curves (50 < N <= 500, trimmed to rounds present in every
    fold) for every pipeline arm, plus the age/sex-stratified arm (its own grid, 50 <= N <= 500,
    raw) when available for this setting."""
    dd = load_cache(setting)
    out = []
    for key, df in dd.items():
        if not len(df):
            continue
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500)]
        c = df.groupby(["Disease", "method", "Number of samples"])[metric].mean().reset_index()
        c.columns = ["disease", "method", "n", metric]
        c["model"] = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}[key]
        out.append(c)
    curves = _smooth(pd.concat(out, ignore_index=True), metric, ["model", "method", "disease"])
    strat_path = os.path.join(INTERMEDIARY, STRATIFIED_FILES[setting])
    if os.path.exists(strat_path):
        st = pd.read_csv(strat_path).dropna(subset=["disease", "ml_model"])
        st["disease"] = st["disease"].replace(NAME_MAP)
        if metric == "normalized-AUPRC":
            st[metric] = st["AUPRC"] / st["prevalence"]
        st = st[(st.cohort_size >= 50) & (st.cohort_size <= 500)]
        c = st.groupby(["ml_model", "disease", "cohort_size"])[metric].mean().reset_index()
        c.columns = ["model", "disease", "n", metric]
        c["method"] = "Stratified"
        curves = pd.concat([curves, c], ignore_index=True)
    # else: age/sex-stratified baseline not yet computed for this setting (only "diagnosis" has it) --
    # every other baseline (Coreset, Entropy, BADGE, PSM-*) is still compared below.
    return curves
STRATIFIED_FILES = {
    "diagnosis": "age_sex_stratified_runs.csv",
    "prognosis_proteomics": "age_sex_stratified_runs_prognosis_proteomics.csv",
    "prognosis_metabolomics": "age_sex_stratified_runs_prognosis_metabolomics.csv",
    "stanford_neonatal": "age_sex_stratified_runs_stanford_neonatal_metabolites.csv",
    "multimodal": "age_sex_stratified_runs_multimodal_ehr_proteomics.csv",
}
TITLES = {"diagnosis": "Diagnosis (proteomics, n = 10 diseases)",
          "prognosis_proteomics": "Prognosis, proteomics (n = 10 diseases)",
          "prognosis_metabolomics": "Prognosis, metabolomics (n = 8 diseases)",
          "stanford_neonatal": "Neonatal, clinical metabolites (n = 6 conditions)",
          "multimodal": "Multimodal EHR + proteomics (n = 30 diseases)"}
NAME_MAP = {  # raw run labels -> display names used in every other table
    "Chronic knidney disease": "CKD", "Chronic kidney disease": "CKD", "Chronic liver disease": "CLD",
    "Type-2 diabetes": "Type-2 Diabetes", "All-cause dementia": "AD - other dementias",
    "Parkinson’s disease and parkinsonism": "PD - other parkinsonism",
    "Schizophrenia, schizotypal and delusional disorders": "Schizophrenia",
    "OTHER_RD": "Respiratory Diseases", "OTHER_GI": "Gastrointestinal Diseases",
    "JAUNDICE": "Jaundice", "ATELECTASIS": "Atelectasis",
}
BASELINES = [("PSM-SELECTA", "SELECTA-PSM"), ("PSM-Uniform", "Uniform-PSM"), ("Coreset", "Coreset"),
             ("Badge", "BADGE"), ("Entropy", "Entropy"), ("Uniform", "Uniform"),
             ("Stratified", "Age/sex stratified")]
COLORS = {**PALETTE, "Stratified": "#4FB0C6"}
COLORS["Stratified"] = "#8E6C8A"  # distinct from BADGE's aqua
MODELS = ["EN", "XGBoost", "MLP"]
METRICS = [("AUROC", "AUROC"), ("normalized-AUPRC", "AUPRC")]


def stratified_aulc(setting):
    path = os.path.join(INTERMEDIARY, STRATIFIED_FILES[setting])
    if not os.path.exists(path):
        # Age/sex-stratified baseline is only computed for "diagnosis" as of this run -- the other
        # six pipeline baselines (Coreset, Entropy, BADGE, PSM-*) are unaffected, so return no
        # "Stratified" rows here rather than letting the whole setting's comparison fail.
        return pd.DataFrame({"disease": pd.Series(dtype=str), "method": pd.Series(dtype=str),
                              "model": pd.Series(dtype=str), "metric": pd.Series(dtype=str),
                              "norm_aulc": pd.Series(dtype=float)})
    d = pd.read_csv(path).dropna(subset=["disease", "ml_model"])
    d["disease"] = d["disease"].replace(NAME_MAP)
    d["normalized-AUPRC"] = d["AUPRC"] / d["prevalence"]
    d = d[(d.cohort_size >= 50) & (d.cohort_size <= 500)]
    rows = []
    for metric, _ in METRICS:
        curves = d.groupby(["ml_model", "disease", "cohort_size"])[metric].mean().reset_index()
        for (model, disease), g in curves.groupby(["ml_model", "disease"]):
            g = g.sort_values("cohort_size")
            rows.append({"disease": disease, "method": "Stratified", "model": model, "metric": metric,
                         "norm_aulc": get_aulc(g.cohort_size.values, g[metric].values)[1]})
    return pd.DataFrame(rows)


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def _pct_gain_per_disease(curves, metric, baseline_method):
    """Per-disease % gain of SELECTA over `baseline_method`: mean, across cohort-size grid points,
    of (SELECTA-baseline)/baseline x 100 -- same point-estimate definition as
    PlotResults.plot_mean_performance, generalized from "vs Uniform" to "vs any baseline"."""
    cm = curves[curves.method == baseline_method].rename(columns={metric: f"baseline_{metric}"})
    m = curves[curves.method == "SELECTA"].merge(cm, on=["model", "disease", "n"])
    m["gain"] = (m[metric] - m[f"baseline_{metric}"]) / m[f"baseline_{metric}"] * 100
    return m.groupby(["model", "disease"])["gain"].mean().reset_index()


def stats_for(setting):
    out = []
    for metric, _ in METRICS:
        curves = _pipeline_curves(setting, metric)
        for model in MODELS:
            cm = curves[curves.model == model]
            rows = []
            for b, label in BASELINES:
                if b not in set(cm.method) or "SELECTA" not in set(cm.method):
                    continue
                gain = _pct_gain_per_disease(cm, metric, b)["gain"]
                if gain.empty:
                    continue
                lo, hi = boot_ci(gain)
                rows.append({"setting": setting, "metric": metric, "model": model, "baseline": label,
                             "n_diseases": len(gain), "mean_diff": gain.mean(), "ci_lo": lo, "ci_hi": hi,
                             "n_selecta_higher": int((gain > 0).sum()), "p_raw": wilcoxon(gain).pvalue})
            out.append(pd.DataFrame(rows))
    return adjust_benchmark(pd.concat(out, ignore_index=True), ["setting", "metric"])


def stars(p):
    return "****" if p <= 1e-4 else "***" if p <= 1e-3 else "**" if p <= 1e-2 else "*" if p <= 0.05 else "n.s."


def fmt_p(p):
    return f"P = {p:.4f}" if p >= 1e-4 else f"P = {p:.1e}"


def draw(ax, st, show_labels, annotate="full", fs=8, label_fs=8.5, xlim=None):
    labels = [lab for _, lab in BASELINES if lab in set(st.baseline)]
    key = {lab: b for b, lab in BASELINES}
    for i, lab in enumerate(labels):
        r = st[st.baseline == lab].iloc[0]
        y = len(labels) - 1 - i
        c = COLORS[key[lab]]
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=2.2, solid_capstyle="butt")
        ax.plot(r.mean_diff, y, "D", color=c, ms=6, mec="white", mew=0.6, zorder=3)
        txt = f"{stars(r.p_adj)} {fmt_p(r.p_adj)}" if annotate == "full" else stars(r.p_adj)
        ax.text(r.ci_hi, y + 0.02, "  " + txt, va="center", ha="left", fontsize=fs, color="#262626")
    ax.axvline(0, color="#262626", ls="--", lw=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1] if show_labels else [], fontsize=label_fs)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    if xlim:
        ax.set_xlim(*xlim)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figure(setting, st):
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path", "font.size": 9})
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for row, (metric, mlabel) in enumerate(METRICS):
        sub = st[st.metric == metric]
        hi = (sub.ci_hi.max()) * 1.55
        lo = min(0, sub.ci_lo.min()) - 0.03 * hi
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            draw(ax, sub[sub.model == model], col == 0, xlim=(lo, hi))
            ax.set_xlabel(f"% gain over baseline, {mlabel}\n(SELECTA vs baseline)", fontsize=9)
            if row == 0:
                ax.set_title(model, fontsize=11, fontweight="bold")
            ax.text(-0.02 if col else -0.36, 1.04, "abcdefghi"[row * 3 + col], transform=ax.transAxes,
                    fontsize=12, fontweight="bold", ha="right")
    red = reduction_summary(setting).rename(columns={"mean_reduction": "mean_diff"})
    red["p_adj"] = red["p_adj"].fillna(1.0)
    for col, model in enumerate(MODELS):
        ax = axes[2, col]
        sub = red[red.model == model]
        draw(ax, sub, col == 0, xlim=(-30, 125))
        labels = [lab for _, lab in BASELINES if lab in set(sub.baseline)]
        for r in sub.itertuples():
            if r.n_censored >= r.n_diseases / 2:
                ax.text(r.ci_lo - 3, len(labels) - 1 - labels.index(r.baseline), "\u2265", ha="right", va="center",
                        fontsize=11, color="#262626")
        ax.set_xlabel("Cohort-size reduction vs baseline\nat equal AUROC (%)", fontsize=9)
        ax.text(-0.02 if col else -0.36, 1.04, "abcdefghi"[6 + col], transform=ax.transAxes, fontsize=12,
                fontweight="bold", ha="right")
    n = int(st.n_diseases.max())
    fig.suptitle(f"{TITLES[setting]}: SELECTA vs every baseline, disease-paired", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005, "Mean % gain over baseline and 95% bootstrap CI over diseases; one-sample Wilcoxon "
             f"signed-rank vs 0, BH-adjusted (vs uniform across models; other baselines across themselves). Age/sex stratified: same coverage "
             "selection on age decile × sex instead of the EHR embedding. Bottom row: % fewer patients SELECTA needs "
             "for equal AUROC (S10 definition); \u2265: at least half the diseases at the lower bound "
             "(SELECTA above the baseline over the whole range); P: Wilcoxon vs 0, BH.", ha="center", fontsize=7.5,
             color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    ensure(STATISTICS / setting)
    base = os.path.join(STATISTICS, setting, "Fig_baseline_comparison")
    for ext in ("svg", "png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)




# ----------------------------------------------------------------------------- cohort reduction vs every baseline
def _auroc_curves(setting):
    """Raw (GAIN_SMOOTHING_SPAN = 1) AUROC curves (50 < N <= 500, trimmed to rounds present in every fold) for every
    pipeline arm, plus the age/sex-stratified arm (its own grid, 50 <= N <= 500) -- same curve prep
    as stats_for/_pct_gain_per_disease, so the gain and reduction numbers "vs every baseline" are
    computed on the same input as each other and as the uniform-only panels."""
    return _pipeline_curves(setting, "AUROC")


def _iso(perf, n):
    from sklearn.isotonic import IsotonicRegression
    o = np.argsort(perf, kind="mergesort")
    p, y = np.asarray(perf)[o], IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(perf, n)[o]
    keep = np.r_[p[1:] != p[:-1], True]
    return p[keep], y[keep], np.unique(y).size


def reduction_vs_baselines(setting):
    """Per disease x model x baseline: % fewer patients SELECTA needs for equal AUROC (S10 definition:
    isotonic inversion averaged over the shared AUROC range, 50 points). When SELECTA's whole curve lies
    above the baseline's (no shared range), the reduction is censored at its lower bound
    100 * (1 - N_min(SELECTA) / N_max(baseline)); curves with < 3 isotonic levels are excluded as flat."""
    c = _auroc_curves(setting)
    rows = []
    for (model, disease), g in c.groupby(["model", "disease"]):
        s = g[g.method == "SELECTA"].sort_values("n")
        if len(s) < 2:
            continue
        ps, ns, ls = _iso(s.AUROC.values, s.n.values)
        for b, label in BASELINES:
            u = g[g.method == b].sort_values("n")
            if len(u) < 2:
                continue
            pu, nu, lu = _iso(u.AUROC.values, u.n.values)
            lo, hi = max(pu.min(), ps.min()), min(pu.max(), ps.max())
            if min(ls, lu) < 3 and (lo < hi or b == "Uniform"):
                continue  # flat curve: inversion arbitrary (vs Uniform always excluded, as in S10-S18)
            if lo < hi:
                grid = np.linspace(lo, hi, 50)
                fu, fs = np.interp(grid, pu, nu), np.interp(grid, ps, ns)
                red, censored = np.mean((fu - fs) * 100 / fu), False
            elif ps.min() >= pu.max():
                red, censored = 100 * (1 - s.n.min() / u.n.max()), True
            else:  # baseline entirely above SELECTA
                red, censored = -100 * (1 - u.n.min() / s.n.max()), True
            rows.append({"setting": setting, "model": model, "disease": disease, "baseline": label,
                         "reduction": red, "censored": censored})
    return pd.DataFrame(rows)


def reduction_summary(setting):
    r = reduction_vs_baselines(setting)
    out = []
    for (model, label), g in r.groupby(["model", "baseline"]):
        lo, hi = boot_ci(g.sort_values("disease").reduction)
        p = wilcoxon(g.reduction).pvalue if len(g) >= 3 and (g.reduction != 0).any() else np.nan
        out.append({"setting": setting, "model": model, "baseline": label, "n_diseases": len(g),
                    "n_censored": int(g.censored.sum()), "mean_reduction": g.reduction.mean(),
                    "ci_lo": lo, "ci_hi": hi, "p_raw": p})
    return adjust_benchmark(pd.DataFrame(out), ["setting"])


def run():
    allst, allred = [], []
    for setting in STRATIFIED_FILES:
        st = stats_for(setting)
        figure(setting, st)
        allst.append(st)
        allred.append(reduction_summary(setting))
        print(f"=== {setting}")
        print(st[["metric", "model", "baseline", "n_diseases", "mean_diff", "p_adj"]].round(4).to_string(index=False))
    pd.concat(allst).to_csv(os.path.join(STATISTICS, "baseline_comparison_stats.csv"), index=False)
    pd.concat(allred, ignore_index=True).to_csv(os.path.join(STATISTICS, "reduction_vs_baselines_stats.csv"), index=False)


if __name__ == "__main__":
    run()
