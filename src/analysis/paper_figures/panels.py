"""Panels of the paper's figures, each drawn as its own matplotlib figure.

Each function draws one panel (or one row of panels) at the pixel size it has in the paper (``box`` = (x0, y0, x1,
y1) in px at 96 px per inch; ``rect`` = the axes inside that box). The notebooks call these functions and save every
panel as SVG, PDF and PNG in src/analysis/figures/ (``notebook_helpers.save_panel``).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import INTERMEDIARY, FIGURES, STATISTICS, CROSS_TASK, TABLES, ensure, load_cache


MODEL_STYLE = {  # colours used in every figure
    "mlp": ("MLP", "o", "#475b63", 0.0),
    "xgboost": ("XGBoost", "x", "#729b79", -0.2),
    "en": ("EN", "s", "#79872a", 0.2),
}
INK, GRID = "#262626", "#e6e6e6"

FONT = "Arial"  # one font for every figure (journal house style)
STYLE = {"font.family": FONT, "font.sans-serif": [FONT], "svg.fonttype": "path",
         "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.grid": False,
         "xtick.color": INK, "ytick.color": INK, "savefig.bbox": None, "savefig.pad_inches": 0,
         "figure.autolayout": False, "axes.titleweight": "normal", "axes.labelweight": "normal",
         "axes.spines.top": True, "axes.spines.right": True, "axes.spines.left": True,
         "axes.spines.bottom": True, "legend.frameon": False, "lines.linewidth": 1.5}
plt.rcParams.update(STYLE)


# ----------------------------------------------------------------------------- data
def improvement(setting, metric):
    df = pd.read_csv(os.path.join(STATISTICS, setting, f"_improvement_stats_{metric}.csv"))
    df = df[df.method == "SELECTA"]
    return df.rename(columns={"mean_improvement": "mean", "std_improvement": "sd"})


def reduction(setting):
    df = pd.read_csv(os.path.join(STATISTICS, setting, "_reduction_stats_AUROC.csv"))
    return df.rename(columns={"mean_reduction": "mean", "std_reduction": "sd"})


# ----------------------------------------------------------------------------- drawing
def px_axes(fig, box, rect):
    """Add axes at px coordinates rect=(x0, y0, x1, y1) inside the panel box."""
    bx0, by0, bx1, by1 = box
    w, h = bx1 - bx0, by1 - by0
    x0, y0, x1, y1 = rect
    return fig.add_axes([(x0 - bx0) / w, (by1 - y1) / h, (x1 - x0) / w, (y1 - y0) / h])


def new_figure(box):
    plt.rcParams.update(STYLE)  # importing the legacy plotting module changes global rcParams
    w, h = box[2] - box[0], box[3] - box[1]
    return plt.figure(figsize=(w / 96, h / 96), dpi=96)


def forest(ax, frames, diseases, xlim, xticks, show_labels, tick_fs, label_fs, ms=8, clip=False):
    pos = {d: i for i, d in enumerate(sorted(diseases, reverse=True))}
    for key, df in frames.items():
        name, marker, color, off = MODEL_STYLE[key]
        d = df[df.ml_model == key]
        d = d[d.Disease.isin(pos)]
        y = d.Disease.map(pos) + off
        ax.errorbar(d["mean"], y, xerr=d["sd"], fmt="none", ecolor=color, alpha=0.5,
                    elinewidth=1.2, capsize=3, zorder=2)
        inside = d["mean"].between(*xlim) if clip else np.ones(len(d), bool)
        ax.scatter(d["mean"][inside], y[inside], marker=marker, s=ms ** 2, color=color, zorder=3,
                   linewidths=1.5 if marker == "x" else 0)
        if clip:  # values beyond the shared range: arrow at the edge + value
            for v, yy in zip(d["mean"][~inside], y[~inside]):
                edge = xlim[1] if v > xlim[1] else xlim[0]
                ax.scatter(edge, yy, marker=">" if v > xlim[1] else "<", s=(ms * 0.9) ** 2, color=color, zorder=4,
                           clip_on=False)
                ax.text(edge, yy + 0.32, f"{v:.0f}", ha="right" if v > xlim[1] else "left", va="center",
                        fontsize=tick_fs * 0.9, color=color)
    ax.axvline(0, color="black", ls="--", lw=0.8, zorder=1)
    ax.set_ylim(-0.6, len(pos) - 0.4)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_yticks(range(len(pos)))
    ax.set_yticklabels(list(pos) if show_labels else [], fontsize=label_fs)
    ax.tick_params(axis="x", labelsize=tick_fs, length=4)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


LABEL_BREAKS = {"All ischemic heart disease": "All ischemic\nheart disease",
                "Cerebrovascular diseases": "Cerebrovascular\ndiseases"}


def wrap_labels(diseases, width=None):
    return {d: LABEL_BREAKS.get(d, d) for d in diseases}


def forest_row(setting, box, cols, limits, tick_fs, label_fs, ms=8, wrap=18):
    """One row of [AUROC gain | AUPRC gain | cohort reduction] forest plots."""
    frames = [{k: improvement(setting, "AUROC") for k in MODEL_STYLE},
              {k: improvement(setting, "normalized-AUPRC") for k in MODEL_STYLE},
              {k: reduction(setting) for k in MODEL_STYLE}]
    diseases = sorted(frames[0]["mlp"].Disease.unique())
    fig = new_figure(box)
    for i, (rect, fr, (xlim, xt)) in enumerate(zip(cols, frames, limits)):
        ax = px_axes(fig, box, rect)
        forest(ax, fr, diseases, xlim, xt, i == 0, tick_fs, label_fs, ms)
        if i == 0:
            wrapped = wrap_labels(sorted(diseases, reverse=True), wrap)
            ax.set_yticklabels([wrapped[d] for d in sorted(diseases, reverse=True)],
                               fontsize=label_fs, linespacing=0.95)
    return fig


def reduction_diagnostic(setting, disease, model, box, rect, tick_fs, legend_fs, ylim=(0, 520),
                         xticks=(0.7, 0.8)):
    """Fig 2F-style panel: cohort size vs AUROC for SELECTA and Uniform, shaded reduction."""
    from .legacy.learning_curves import isotonic_inverse, trim_to_rounds_in_all_folds
    from .legacy.style import PALETTE
    from .paths import DISEASE_RENAME, LEGACY_RENAME

    cache = setting
    if not hasattr(reduction_diagnostic, "_cache"):
        reduction_diagnostic._cache = {}
    if cache not in reduction_diagnostic._cache:
        reduction_diagnostic._cache[cache] = load_cache(cache)
    df = reduction_diagnostic._cache[cache][model].copy()
    df["method"] = df["method"].replace(LEGACY_RENAME)
    df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
    df = trim_to_rounds_in_all_folds(df)
    df = df[(df.Disease == disease) & (df["Number of samples"] > 50)]
    curves = {m: df[df.method == m].groupby("Number of samples")["AUROC"].mean().reset_index()
              for m in ("Uniform", "SELECTA")}
    fr, _ = isotonic_inverse(curves["Uniform"]["AUROC"], curves["Uniform"]["Number of samples"])
    fs, _ = isotonic_inverse(curves["SELECTA"]["AUROC"], curves["SELECTA"]["Number of samples"])
    lo = max(c["AUROC"].min() for c in curves.values())
    hi = min(c["AUROC"].max() for c in curves.values())
    grid = np.linspace(lo, hi, 50)
    red = np.mean((fr(grid) - fs(grid)) * 100 / fr(grid))

    fig = new_figure(box)
    ax = px_axes(fig, box, rect)
    for m, mk in (("Uniform", "o"), ("SELECTA", "s")):
        c = curves[m]
        ax.plot(c["AUROC"], c["Number of samples"], mk, color=PALETTE[m], ms=1.6, alpha=0.8)
    ax.plot(grid, fr(grid), color=PALETTE["Uniform"], lw=1)
    ax.plot(grid, fs(grid), color=PALETTE["SELECTA"], lw=1)
    ax.fill_between(grid, fs(grid), fr(grid), color="grey", alpha=0.4, lw=0,
                    label=f"{red:.0f}% reduction")
    ax.legend(loc="upper left", fontsize=legend_fs, frameon=True, handlelength=1.6,
              borderpad=0.3, labelspacing=0.2)
    ax.set_ylim(*ylim)
    ax.set_yticks([0, 200, 400])
    ax.set_xticks(xticks)
    ax.tick_params(labelsize=tick_fs, length=4)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    return fig, red


# ----------------------------------------------------------------------------- Fig 2B learning curves
CURVE_METHODS = ["Badge", "Entropy", "Coreset", "PSM-Uniform", "PSM-SELECTA", "Uniform", "SELECTA"]  # draw order
TITLE_BREAKS = {"All ischemic heart disease": "All ischemic\nheart disease",
                "Cerebrovascular diseases": "Cerebrovascular\ndiseases",
                "Depressive episode": "Depressive\nepisode", "Rheumatoid arthritis": "Rheumatoid\narthritis"}


def learning_curves(setting, model, box, rects, tick_fs, title_fs, label_fs, metric="AUROC"):
    """Raw fold-averaged learning curves (trimmed to rounds present in every fold),
    one axes per disease in alphabetical order across rects."""
    from .legacy.learning_curves import trim_to_rounds_in_all_folds
    from .legacy.style import PALETTE
    from .paths import DISEASE_RENAME, LEGACY_RENAME
    df = load_cache(setting)[model].copy()
    df["method"] = df["method"].replace(LEGACY_RENAME)
    df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
    df = trim_to_rounds_in_all_folds(df)
    df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500)]
    curves = df.groupby(["Disease", "method", "Number of samples"])[metric].mean().reset_index()
    fig = new_figure(box)
    for i, (disease, rect) in enumerate(zip(sorted(curves.Disease.unique()), rects)):
        ax = px_axes(fig, box, rect)
        for m in CURVE_METHODS:
            c = curves[(curves.Disease == disease) & (curves.method == m)]
            ax.plot(c["Number of samples"], c[metric], color=PALETTE[m], lw=1.1 if m == "SELECTA" else 0.9)
        ax.set_xlim(0, 510)
        ax.set_xticks([0, 500])
        ax.tick_params(labelsize=tick_fs, length=3)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
        ax.set_title(TITLE_BREAKS.get(disease, disease), fontsize=title_fs, pad=3, linespacing=0.9)
    fig.text((rects[0][0] - 52 - box[0]) / (box[2] - box[0]), 0.5, metric, rotation=90,
             ha="center", va="center", fontsize=label_fs)
    fig.text(0.5, (box[3] - 616) / (box[3] - box[1]), "Cohort size", ha="center", va="center",
             fontsize=label_fs)
    return fig


# ----------------------------------------------------------------------------- Fig 2C coverage
COVERAGE_CSV = f"{INTERMEDIARY}/clinical_coverage_per_disease_fold_diagnosis.csv"


def coverage_panel(box, rect, tick_fs, title_fs, legend_fs, p_fs, n_boot=2000):
    """Average minimum distance to the nearest covered sample vs cohort size.
    Disease is the unit: per disease mean over folds, then mean across diseases with a
    95% bootstrap band over diseases; P from the disease-paired Wilcoxon on the
    per-disease mean over cohort sizes, BH-adjusted across the five coverage metrics."""
    from scipy.stats import wilcoxon
    from .legacy.style import PALETTE
    d = pd.read_csv(COVERAGE_CSV)
    d["Method"] = d["Method"].replace({"random": "Uniform"})
    per = d.groupby(["Method", "Disease", "Training set size"])["Average coverage"].mean().unstack("Disease")
    fig = new_figure(box)
    ax = px_axes(fig, box, rect)
    rng = np.random.default_rng(0)
    for m in ("SELECTA", "Uniform"):
        mat = per.loc[m]                       # cohort size x disease
        x, v = mat.index.values, mat.values
        idx = rng.integers(0, v.shape[1], (n_boot, v.shape[1]))
        boots = v[:, idx].mean(axis=2)         # cohort size x n_boot
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=1)
        ax.fill_between(x, lo, hi, color=PALETTE[m], alpha=0.25, lw=0)
        ax.plot(x, v.mean(axis=1), color=PALETTE[m], lw=1.2, label=m)
    from paper_figures.multiplicity import p_adjust
    _pv = []
    for _m in ("Average coverage", "Worst-case coverage", "Coverage Uniformity", "Supgroup coverage (10)",
               "Supgroup coverage (1)"):             # the five coverage metrics tested (Supplementary Figure S4A)
        _piv = d.groupby(["Disease", "Method"])[_m].mean().unstack().dropna()
        _pv.append(wilcoxon(_piv["SELECTA"], _piv["Uniform"]).pvalue)
    p = p_adjust(_pv)[0]                                    # BH across the five coverage metrics
    ax.text(0.98, 0.95, f"P-value: {p:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=p_fs)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=legend_fs, frameon=False, handlelength=2.2)
    ax.set_xlim(-15, 515)
    ax.set_ylim(7.6, 21.2)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_yticks([8, 10, 12, 14, 16, 18, 20])
    ax.tick_params(labelsize=tick_fs, length=3)
    ax.set_xlabel("Cohort size", fontsize=tick_fs + 0.5, labelpad=1)
    ax.set_title("Average Minimum Distance\nto Nearest Covered Sample", fontsize=title_fs, pad=4)
    return fig, p


# ----------------------------------------------------------------------------- Fig 2D boxplots
METHOD_ROWS = ["SELECTA", "Uniform", "Coreset", "Entropy", "PSM-SELECTA", "PSM-Uniform", "Badge"]


def stars(p):
    return "****" if p <= 1e-4 else "***" if p <= 1e-3 else "**" if p <= 1e-2 else "*" if p <= 0.05 else ""


def baseline_forest(setting, box, groups, tick_fs, label_fs, title_fs, star_fs):
    """Fig 2D: % gain of SELECTA over each baseline (mean, 95% bootstrap CI),
    stars from the BH-adjusted Wilcoxon signed-rank test of the per-disease gains (paper_figures/baseline_comparison.py)."""
    from . import baseline_comparison as bcf
    st = bcf.stats_for(setting)
    fig = new_figure(box)
    first = True
    for metric, panels, xlim, xticks in groups:
        for model, rect in panels:
            ax = px_axes(fig, box, rect)
            bcf.draw(ax, st[(st.metric == metric) & (st.model == model)], first, annotate="stars",
                     fs=star_fs, label_fs=label_fs, xlim=xlim)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(True)
            ax.set_xticks(xticks)
            ax.set_xticklabels([f"{v:g}" for v in xticks])
            ax.tick_params(axis="x", labelsize=tick_fs, length=3)
            ax.set_title(model, fontsize=title_fs, pad=3)
            first = False
    return fig


# ----------------------------------------------------------------------------- glyph-text replacement


# ----------------------------------------------------------------------------- builders


def auto_limits(setting):
    """x-limits/ticks per column from the data (mean ± sd), always including 0."""
    from matplotlib.ticker import MaxNLocator
    out = []
    for frame in (improvement(setting, "AUROC"), improvement(setting, "normalized-AUPRC")):
        lo = min(0, (frame["mean"] - frame["sd"].fillna(0)).min())
        hi = max(0, (frame["mean"] + frame["sd"].fillna(0)).max())
        pad = 0.06 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ticks = [t for t in MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(*lim) if lim[0] <= t <= lim[1]]
        out.append((lim, ticks))
    out.append(((-125, 125), [-100, 0, 100]))
    return out


# ============================================================================= round 5 layouts
SERIF = "Arial"


def delta_by_model(ax, st, labels_on, label_fs, tick_fs, ms):
    """Rows = baselines; one marker per model (offset), 95% CI bar; filled when the
    BH-adjusted disease-paired P < 0.05, open otherwise."""
    from . import baseline_comparison as bcf
    labels = [lab for _, lab in bcf.BASELINES if lab in set(st.baseline)]
    pos = {lab: len(labels) - 1 - i for i, lab in enumerate(labels)}
    model_key = {"MLP": "mlp", "XGBoost": "xgboost", "EN": "en"}
    for model in ("MLP", "XGBoost", "EN"):
        _, marker, color, off = MODEL_STYLE[model_key[model]]
        d = st[st.model == model]
        for r in d.itertuples():
            y = pos[r.baseline] + off * 1.4
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=color, lw=1.6, alpha=0.6, solid_capstyle="butt")
            sig = r.p_adj < 0.05
            # XGBoost uses a filled cross ("X") here so that filled (significant) vs open (n.s.) is
            # visible for every model; a plain "x" has no interior to fill
            mk = "X" if marker == "x" else marker
            ax.scatter(r.mean_diff, y, marker=mk, s=(ms * (1.15 if mk == "X" else 1)) ** 2, zorder=3, linewidths=1.5,
                       facecolor=color if sig else "white", edgecolor=color)
    ax.axvline(0, color="black", ls="--", lw=0.8, zorder=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1] if labels_on else [], fontsize=label_fs)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.tick_params(axis="x", labelsize=tick_fs, length=4)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def nice_ticks(lim):
    from matplotlib.ticker import MaxNLocator
    return [t for t in MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(*lim) if lim[0] <= t <= lim[1]]


def fig3_row(setting, box, y0, y1, cols, label_fs, tick_fs, ms, captions=False, cap_fs=22, delta_lims=None,
             shared_red=False):
    """[baseline labels | delta AUROC | delta AUPRC | disease labels | cohort reduction]."""
    from . import baseline_comparison as bcf
    st = bcf.stats_for(setting)
    fig = new_figure(box)
    for i, metric in enumerate(("AUROC", "normalized-AUPRC")):
        ax = px_axes(fig, box, (cols[i][0], y0, cols[i][1], y1))
        sub = st[st.metric == metric]
        lo, hi = min(0, sub.ci_lo.min()), max(0, sub.ci_hi.max())
        pad = 0.08 * (hi - lo)
        lim = (delta_lims or {}).get(metric) or (lo - pad, hi + pad)
        delta_by_model(ax, sub, i == 0, label_fs, tick_fs, ms)
        ax.set_xlim(*lim)
        ax.set_xticks(nice_ticks(lim))
        if captions:
            name = "AUROC" if metric == "AUROC" else "AUPRC"
            ax.set_xlabel(f"% gain over baseline ({name})\nSELECTA vs baseline", fontsize=cap_fs,
                          fontname=SERIF, labelpad=6)
    red = {k: reduction(setting) for k in MODEL_STYLE}
    diseases = sorted(red["mlp"].Disease.unique())
    ax = px_axes(fig, box, (cols[2][0], y0, cols[2][1], y1))
    if shared_red:
        (rl, rt) = SHARED["red"]
        forest(ax, red, diseases, rl, rt, True, tick_fs, label_fs, ms, clip=True)
        ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in sorted(diseases, reverse=True)], fontsize=label_fs)
        ax.grid(True, axis="x", color="#ececec", lw=0.6)
        ax.grid(False, axis="y")
    else:
        forest(ax, red, diseases, (-125, 125), [-100, 0, 100], True, tick_fs, label_fs, ms)
        wrapped = wrap_labels(sorted(diseases, reverse=True))
        ax.set_yticklabels([wrapped[d] for d in sorted(diseases, reverse=True)], fontsize=label_fs, linespacing=0.95)
    if captions:
        ax.set_xlabel("Cohort-size reduction\nvs uniform at equal\nAUROC (%)", fontsize=cap_fs, fontname=SERIF, labelpad=6)
    return fig


def reduction_strip(setting, box, rect, tick_fs, label_fs, title_fs):
    """Fig 2F: per-disease cohort-size reduction at equal AUROC (circles), mean (diamond)
    and 95% bootstrap CI over diseases, one column per model."""
    red = reduction(setting)
    fig = new_figure(box)
    ax = px_axes(fig, box, rect)
    order = [("en", "EN"), ("xgboost", "XGBoost"), ("mlp", "MLP")]
    rng = np.random.RandomState(0)
    for i, (k, name) in enumerate(order):
        v = red[red.ml_model == k]["mean"].values
        color = MODEL_STYLE[k][2]
        ax.scatter(i + (rng.rand(len(v)) - 0.5) * 0.35, v, s=34, facecolor="white", edgecolor=color,
                   linewidths=1.4, zorder=3)
        m = v.mean()
        b = np.random.default_rng(0).choice(v, (10000, len(v))).mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        ax.plot([i + 0.3, i + 0.3], [lo, hi], color=color, lw=2.2, zorder=4)
        ax.scatter(i + 0.3, m, marker="D", s=70, color=color, zorder=5)
        ax.text(i + 0.42, m, f"{m:.0f}%", ha="left", va="center", fontsize=tick_fs, color=color)
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in order], fontsize=label_fs)
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylabel("Cohort-size reduction at equal\nAUROC vs uniform (%)", fontsize=label_fs)
    ax.tick_params(labelsize=tick_fs, length=4)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Cohort-size reduction\n(10 diseases)", fontsize=title_fs, pad=6)
    return fig


INTERP_COLS = [("Non-zero features topk", "# non-zero (\u2193)", "swarm"), ("Gini topk", "Gini topk (\u2191)", "curve"),
               ("Coefficient of variation topk", "Coefficient of variation (\u2193)", "swarm"),
               ("% explained prediction", "% explained prediction (\u2191)", "curve"),
               ("Rank correlation", "Rank correlation (\u2191)", "swarm"), ("Jaccard", "Jaccard (\u2191)", "curve")]


def _swarm_offsets(v, width=0.3, bins=14):
    """Deterministic beeswarm: spread points that share a value bin symmetrically."""
    v = np.asarray(v, float)
    edges = np.linspace(np.nanmin(v), np.nanmax(v) + 1e-12, bins + 1)
    idx = np.clip(np.digitize(v, edges) - 1, 0, bins - 1)
    off = np.zeros(len(v))
    for b in np.unique(idx):
        members = np.where(idx == b)[0]
        k = len(members)
        if k > 1:
            off[members] = np.linspace(-width / 2, width / 2, k) * min(1, k / 6)
    return off


def interpretability_panel(model, metric, label, kind, box, rect, tick_fs, label_fs, p_fs, topk_max=1500):
    """Fig 4 C-H: SELECTA vs Uniform, mean +/- 95% CI across the 30 diseases at each top-k
    (curves) or per-disease paired values (strip); BH-adjusted disease-paired P."""
    from .legacy.style import PALETTE
    df = pd.read_csv(f"{INTERMEDIARY}/interpretability_metrics_{model}.csv")
    hp = pd.read_csv(f"{INTERMEDIARY}/interpretability_pvalues_adj.csv")
    p = hp[(hp.model == model) & (hp.metric == metric)].p_adj.iloc[0]
    fig = new_figure(box)
    ax = px_axes(fig, box, rect)
    if kind == "curve":
        d = df[df.TopK <= topk_max]
        for method, ls in (("Random", "--"), ("SELECTA", "-")):
            per = d[d.Method == method].groupby(["TopK", "Disease"])[metric].mean().unstack()
            mu, se = per.mean(1), per.std(1) / np.sqrt(per.shape[1])
            c = PALETTE["Uniform" if method == "Random" else "SELECTA"]
            ax.plot(per.index, mu, color=c, ls=ls, lw=1.4)
            ax.fill_between(per.index, mu - 1.96 * se, mu + 1.96 * se, color=c, alpha=0.2, lw=0)
        ax.set_xlabel("TopK features", fontsize=label_fs, labelpad=1)
        ax.set_xticks([0, 1000])
        ax.text(0.96, 0.06, f"P = {p:.1e}" if p < 1e-3 else f"P = {p:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=p_fs)
    elif kind == "box":
        # one value per disease = mean over top-K <= topk_max (the quantity tested); paired boxes as in the
        # original figure, bracket with BH-adjusted stars
        piv = df[df.TopK <= topk_max].groupby(["Disease", "Method"])[metric].mean().unstack().dropna()
        cols = [("SELECTA", PALETTE["SELECTA"]), ("Random", "#333333")]
        for _, r in piv.iterrows():
            ax.plot([0, 1], [r["SELECTA"], r["Random"]], color="#a8a8a8", lw=0.6, zorder=1)
        rng = np.random.RandomState(1)
        for k, (method, c) in enumerate(cols):
            v = piv[method].values
            ax.boxplot([v], positions=[k], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="none", edgecolor=c, lw=1.3), medianprops=dict(color=c, lw=1.3),
                       whiskerprops=dict(color=c, lw=1.1), capprops=dict(color=c, lw=1.1))
            ax.scatter(np.full(len(v), k) + (rng.rand(len(v)) - 0.5) * 0.08, v, s=10, color="#7a7a7a", zorder=3)
        lo, hi = np.nanmin(piv.values), np.nanmax(piv.values)
        span = hi - lo
        yb = hi + 0.08 * span
        ax.plot([0, 0, 1, 1], [yb - 0.02 * span, yb, yb, yb - 0.02 * span], color="#262626", lw=0.9)
        star = "****" if p <= 1e-4 else "***" if p <= 1e-3 else "**" if p <= 1e-2 else "*" if p <= 0.05 else "n.s."
        ax.text(0.5, yb + 0.01 * span, star, ha="center", va="bottom", fontsize=p_fs + 1)
        ax.set_ylim(lo - 0.06 * span, hi + 0.22 * span)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SELECTA", "Uniform"], fontsize=label_fs)
        ax.set_xlim(-0.6, 1.6)
    elif kind == "swarm":
        # one value per disease (mean over top-K <= topk_max, the tested quantity), beeswarm-style
        # dots, lines pairing each disease, thick bar at the mean
        d = df[df.TopK <= topk_max] if metric != "Rank correlation" else df
        piv = d.groupby(["Disease", "Method"])[metric].mean().unstack().dropna()
        for _, r in piv.iterrows():
            ax.plot([0, 1], [r["SELECTA"], r["Random"]], color="#c9c9c9", lw=0.5, zorder=1)
        for k, (method, c) in enumerate((("SELECTA", PALETTE["SELECTA"]), ("Random", "#333333"))):
            v = piv[method].values
            ax.scatter(k + _swarm_offsets(v, width=0.32), v, s=13, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [v.mean()] * 2, color=c, lw=2.4, zorder=4)
        lo, hi = np.nanmin(piv.values), np.nanmax(piv.values)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))
        ax.text(0.96, 0.96, f"P = {p:.1e}" if p < 1e-3 else f"P = {p:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=p_fs)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SELECTA", "Uniform"], fontsize=label_fs)
        ax.set_xlim(-0.6, 1.6)
    else:
        piv = df.groupby(["Disease", "Method"])[metric].mean().unstack().dropna()
        rng = np.random.RandomState(1)
        for k, (method, name) in enumerate((("SELECTA", "SELECTA"), ("Random", "Uniform"))):
            c = PALETTE["SELECTA" if method == "SELECTA" else "Uniform"]
            v = piv[method].values
            ax.scatter(k + (rng.rand(len(v)) - 0.5) * 0.2, v, s=14, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [v.mean()] * 2, color=c, lw=2.4, zorder=4)
        for _, r in piv.iterrows():
            ax.plot([0, 1], [r["SELECTA"], r["Random"]], color="#c7c6c0", lw=0.5, zorder=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SELECTA", "Uniform"], fontsize=label_fs)
        ax.set_xlim(-0.6, 1.6)
        lo, hi = np.nanmin(piv.values), np.nanmax(piv.values)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.22 * (hi - lo))
        ax.text(0.96, 0.95, f"P = {p:.1e}" if p < 1e-3 else f"P = {p:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=p_fs)
    ax.set_ylabel(label, fontsize=label_fs)
    ax.yaxis.set_label_coords(-40 / (rect[2] - rect[0]), 0.5)  # fixed 40 px left of the axis
    ax.tick_params(labelsize=tick_fs, length=3)
    return fig


# ============================================================================= Fig 2G coupling ablation
ABLATION_ARMS = [("kmeans+coverage", "k-means clusters + ranking", "#70789B"),
                 ("Clustering only (random pick)", "Leiden clusters, no ranking", "#CFBB7B"),
                 ("Coreset (ranking only)", "Ranking, no clusters (global k-center)", "#006c67"),
                 ("Uniform", "Neither (uniform sampling)", "#333333")]


def ablation_stats():
    a1 = pd.read_csv(f"{INTERMEDIARY}/ablation_components_stats.csv")
    a2 = pd.read_csv(f"{INTERMEDIARY}/ablation_kmeans_vs_leiden_stats.csv")
    rows = []
    for metric in ("Omics/AUROC", "Omics/AUPRC"):
        for arm, _, _ in ABLATION_ARMS:
            if arm == "kmeans+coverage":
                r = a2[(a2.metric == metric) & (a2.comparison == "SELECTA vs kmeans+coverage")].iloc[0]
            else:
                r = a1[(a1.metric == metric) & (a1.comparison == f"Full SELECTA vs {arm}")].iloc[0]
            rows.append({"metric": metric, "arm": arm, "mean": r.mean_diff_norm_aulc, "lo": r.boot_ci_lo,
                         "hi": r.boot_ci_hi, "p": r.p_adj})
    return pd.DataFrame(rows)


# ============================================================================= Figure 2, round 7
SHORT_NAMES = {"All ischemic heart disease": "IHD", "Cerebrovascular diseases": "Cerebrovascular",
               "Depressive episode": "Depression", "Rheumatoid arthritis": "RA", "Type-2 Diabetes": "T2D",
               "Type-2 diabetes": "T2D", "Chronic knidney disease": "CKD", "Chronic kidney disease": "CKD"}


def e_panel(setting, box, rects, label_fs, tick_fs, cap_fs, ms):
    """Fig 2E: per-disease AUROC gain and AUPRC gain (mean relative improvement across cohort sizes vs uniform, bar = SD across
    cohort sizes; Table S9) and cohort-size reduction at equal AUROC (bar = SD over the matched AUROC range;
    Table S10), short disease names, captions and legend."""
    frames = [{k: improvement(setting, "AUROC") for k in MODEL_STYLE},
              {k: improvement(setting, "normalized-AUPRC") for k in MODEL_STYLE},
              {k: reduction(setting) for k in MODEL_STYLE}]
    diseases = sorted(frames[0]["mlp"].Disease.unique())
    order = sorted(diseases, reverse=True)
    limits = [((-4, 10), [0, 5, 10]), ((-10, 30), [0, 10, 20, 30]), ((-60, 90), [-50, 0, 50])]  # shared with Fig 3
    caps = ["AUROC\nimprovement vs\nuniform (%)", "AUPRC\nimprovement vs\nuniform (%)",
            "Cohort-size reduction\nvs uniform at equal\nAUROC (%)"]
    summ = uniform_summary(setting)
    fig = new_figure(box)
    for i, (rect, fr, (xlim, xt), cap) in enumerate(zip(rects, frames, limits, caps)):
        ax = px_axes(fig, box, rect)
        forest(ax, fr, diseases, xlim, xt, i == 0, tick_fs, label_fs, ms, clip=True)
        if i == 0:
            ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in order], fontsize=label_fs)
        ax.grid(True, axis="x", color="#ececec", lw=0.6)
        ax.grid(False, axis="y")
        key = ("AUROC", "nAUPRC", "red")[i]
        summary_row(ax, summ[key], order, i == 0, label_fs, ms, fmt="{:.0f}%" if key == "red" else "{:+.1f}%")
        for y in range(len(order)):
            ax.axhline(y, color="#f3f3f3", lw=6, zorder=0) if y % 2 else None
        ax.set_xlabel(cap, fontsize=cap_fs, fontname=SERIF, labelpad=4)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker=MODEL_STYLE[k][1], color=MODEL_STYLE[k][2], markersize=ms + 1,
                markeredgewidth=1.5, label=n) for k, n in (("mlp", "MLP"), ("xgboost", "XGBoost"), ("en", "EN"))]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(4 / (box[2] - box[0]), 4 / (box[3] - box[1])),
               fontsize=cap_fs - 2, frameon=False, handletextpad=0.2, labelspacing=0.2)
    return fig


def full_cohort_panel(ax, tick_fs, label_fs):
    """% of the full-cohort AUROC reached with <= 500 profiled individuals, per disease
    (lines pair the two designs), diagnosis setting; P: disease-paired Wilcoxon."""
    from scipy.stats import wilcoxon
    from .legacy.style import PALETTE
    d = pd.read_csv(f"{INTERMEDIARY}/full_cohort_pct_by_model_diagnosis.csv")
    d = d[d.metric == "AUROC"]
    rng = np.random.RandomState(2)
    from paper_figures.multiplicity import p_adjust
    _p = [wilcoxon(*d[d.ml_model == m].pivot(index="disease", columns="arm", values="pct_of_full_cohort").dropna()
                   [["SELECTA", "Uniform"]].values.T).pvalue for m in ("EN", "XGBoost", "MLP")]
    P_ADJ = dict(zip(("EN", "XGBoost", "MLP"), p_adjust(_p)))      # BH across the three models
    for i, model in enumerate(("EN", "XGBoost", "MLP")):
        piv = d[d.ml_model == model].pivot(index="disease", columns="arm", values="pct_of_full_cohort").dropna()
        xs = {"Uniform": i * 3, "SELECTA": i * 3 + 1}
        for _, r in piv.iterrows():
            ax.plot([xs["Uniform"], xs["SELECTA"]], [r["Uniform"], r["SELECTA"]], color="#cfcfcf", lw=0.6, zorder=1)
        for arm, x in xs.items():
            c = PALETTE[arm]
            v = piv[arm].values
            ax.scatter(np.full(len(v), x) + (rng.rand(len(v)) - 0.5) * 0.15, v, s=16, facecolor="white",
                       edgecolor=c, linewidths=1, zorder=2)
            ax.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color=c, lw=2.4, zorder=3)
        p = P_ADJ[model]
        ax.text(i * 3 + 0.5, 105.6, f"P = {p:.3f}", ha="center", va="bottom", fontsize=tick_fs - 0.5)
    ax.axhline(100, color="black", ls="--", lw=0.8)
    ax.set_xticks([0, 1, 3, 4, 6, 7])
    ax.set_xticklabels(["U", "S"] * 3, fontsize=tick_fs)
    for i, model in enumerate(("EN", "XGBoost", "MLP")):
        ax.text(i * 3 + 0.5, -0.3, model, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=label_fs)
    ax.set_ylim(91, 108)
    ax.set_xlim(-0.7, 7.7)
    ax.set_ylabel("% of full-cohort\nAUROC reached", fontsize=label_fs)
    ax.tick_params(labelsize=tick_fs, length=3)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def g_panel(box, label_fs, tick_fs, title_fs, letter_fs):
    """Fig 2G: left, coupling ablation (loss vs full SELECTA when a component is changed);
    right, distance to the full-cohort ceiling."""
    per = pd.read_csv(f"{INTERMEDIARY}/ablation_aulc_per_disease_raw.csv")
    st = ablation_stats()
    arms = [("kmeans+coverage", "k-means instead of Leiden", "#70789B"),
            ("Clustering only (random pick)", "No ranking (random pick)", "#CFBB7B"),
            ("Coreset (ranking only)", "No clustering (k-center)", "#006c67")]
    fig = new_figure(box)
    x0, y0 = box[0], box[1]
    rng = np.random.RandomState(0)
    for k, (metric, name, rect) in enumerate((("Omics/AUROC", "AUROC", (x0 + 285, y0 + 58, x0 + 490, y0 + 182)),
                                              ("Omics/AUPRC", "AUPRC", (x0 + 600, y0 + 58, x0 + 805, y0 + 182)))):
        ax = px_axes(fig, box, rect)
        piv = per[per.metric == metric].pivot(index="disease", columns="strategy", values="raw_norm_aulc")
        for i, (arm, lab, color) in enumerate(arms):
            y = len(arms) - 1 - i
            dlt = (piv["SELECTA"] - piv[arm]).dropna().values
            ax.scatter(dlt, y + (rng.rand(len(dlt)) - 0.5) * 0.3, s=14, facecolor="white", edgecolor=color,
                       linewidths=1, zorder=2)
            r = st[(st.metric == metric) & (st.arm == arm)].iloc[0]
            ax.plot([r.lo, r.hi], [y, y], color=color, lw=2.4, zorder=3, solid_capstyle="butt")
            ax.scatter(r["mean"], y, marker="D", s=46, color=color, zorder=4, edgecolor="white", linewidths=0.5)
            ax.text(1.02, y, f"P = {r.p:.3f}", transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=tick_fs - 1)
        ax.axvline(0, color="black", ls="--", lw=0.8)
        ax.set_ylim(-0.6, len(arms) - 0.3)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([lab for _, lab, _ in arms][::-1] if k == 0 else [], fontsize=label_fs)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=tick_fs, length=3)
        ax.grid(True, axis="x", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(name, fontsize=title_fs, pad=2)
        ax.set_xlabel("\u0394 normalized AULC lost vs SELECTA", fontsize=label_fs - 1, labelpad=2)
    ax = px_axes(fig, box, (x0 + 1010, y0 + 58, x0 + 1385, y0 + 182))
    full_cohort_panel(ax, tick_fs, label_fs)
    n_dis = pd.read_csv(f"{INTERMEDIARY}/full_cohort_pct_by_model_diagnosis.csv").disease.nunique()
    ax.set_title(f"Full-cohort ceiling (n \u2264 500, {n_dis} diseases)", fontsize=title_fs, pad=14)
    fig.text(4 / (box[2] - box[0]), 1 - 4 / (box[3] - box[1]), "G", fontsize=letter_fs, fontweight="bold",
             fontname=SERIF, va="top", ha="left")
    fig.text(40 / (box[2] - box[0]), 1 - 6 / (box[3] - box[1]),
             "Diagnosis: changing either half of SELECTA costs performance (knockout, MLP, 10 diseases)",
             fontsize=title_fs, ha="left", va="top")
    return fig


# ============================================================================= round 8: shared axes, Fig 3 three columns, Fig 4B
SHARED = {"AUROC": ((-4, 10), [0, 5, 10]), "nAUPRC": ((-10, 30), [0, 10, 20, 30]), "red": ((-60, 90), [-50, 0, 50])}
SHORT_NAMES.update({"Gastrointestinal Diseases": "Other GI", "Respiratory Diseases": "Other respiratory",
                    "Cerebrovascular diseases": "Cerebrovascular", "AD - other dementias": "AD/other dementias",
                    "PD - other parkinsonism": "PD/parkinsonism", "Non-Hodgkin lymphoma": "NH lymphoma"})


def model_legend(ax, fs, loc="lower right", with_sig=False):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker=MODEL_STYLE[k][1], color=MODEL_STYLE[k][2], markersize=fs * 0.6,
                markeredgewidth=1.5, label=n) for k, n in (("mlp", "MLP"), ("xgboost", "XGBoost"), ("en", "EN"))]
    if with_sig:
        h += [Line2D([], [], ls="none", marker="s", markerfacecolor="#555555", markeredgecolor="#555555",
                     markersize=fs * 0.55, label="BH P < 0.05"),
              Line2D([], [], ls="none", marker="s", markerfacecolor="white", markeredgecolor="#555555",
                     markersize=fs * 0.55, label="n.s.")]
    ax.legend(handles=h, loc=loc, fontsize=fs, frameon=False, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.2)


def fig4_bcd(box, label_fs, tick_fs, ms, cap_fs, letter_fs, bold):
    """Fig 4 B: % gain vs every baseline (AUROC, AUPRC); C: per-disease AUROC and AUPRC gains;
    D: per-disease cohort-size reduction; multimodal setting, 30 diseases (bold: high prevalence)."""
    from . import baseline_comparison as bcf
    from matplotlib.lines import Line2D
    st = bcf.stats_for("multimodal")
    x0, y0 = box[0], box[1]
    top, bottom = y0 + 46, box[3] - 78
    fig = new_figure(box)
    for i, (metric, name, xr) in enumerate((("AUROC", "AUROC", (205, 395)), ("normalized-AUPRC", "AUPRC", (415, 605)))):
        ax = px_axes(fig, box, (x0 + xr[0], top, x0 + xr[1], top + 290))
        sub = st[st.metric == metric]
        lo, hi = min(0, sub.ci_lo.min()), sub.ci_hi.max()
        lim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        delta_by_model(ax, sub, i == 0, label_fs, tick_fs, ms)
        ax.set_xlim(*lim)
        ax.set_xticks(nice_ticks(lim))
        ax.set_title(name, fontsize=label_fs, pad=3)
        ax.set_xlabel("% gain over baseline\n(SELECTA vs baseline)", fontsize=cap_fs, fontname=SERIF, labelpad=4)
        if i == 1:
            axr = px_axes(fig, box, (x0 + 205, top + 405, x0 + 605, top + 670))
            reduction_vs_baseline_panel(axr, "multimodal", True, label_fs, tick_fs, ms)
            axr.set_title("Cohort-size reduction vs baseline", fontsize=label_fs, pad=3)
            axr.set_xlabel("% fewer patients at equal AUROC", fontsize=cap_fs, fontname=SERIF, labelpad=4)
        if False:  # significance key (now placed with the reduction panel, see below)
            fig.legend(handles=[Line2D([], [], ls="none", marker="s", markerfacecolor="#555555", markeredgecolor="#555555",
                                       markersize=7, label="filled: BH P < 0.05"),
                                Line2D([], [], ls="none", marker="s", markerfacecolor="white", markeredgecolor="#555555",
                                       markersize=7, label="open: n.s.")],
                       loc="upper left", bbox_to_anchor=((x0 + 205 - box[0]) / (box[2] - box[0]),
                                                         1 - (top + 395 - box[1]) / (box[3] - box[1])),
                       fontsize=cap_fs, frameon=False, handletextpad=0.3)
    gain_a = {k: improvement("multimodal", "AUROC") for k in MODEL_STYLE}
    gain_p = {k: improvement("multimodal", "normalized-AUPRC") for k in MODEL_STYLE}
    red = {k: reduction("multimodal") for k in MODEL_STYLE}
    diseases = sorted(gain_a["mlp"].Disease.unique())
    order = sorted(diseases, reverse=True)
    cols = [(gain_a, SHARED["AUROC"], (800, 990), "AUROC\nimprovement vs\nuniform (%)"),
            (gain_p, ((-30, 60), [-25, 0, 25, 50]), (1010, 1200), "AUPRC\nimprovement vs\nuniform (%)"),
            (red, SHARED["red"], (1265, 1495), "Cohort-size reduction\nvs uniform at equal\nAUROC (%)")]
    for i, (fr, (lim, ticks), xr, cap) in enumerate(cols):
        ax = px_axes(fig, box, (x0 + xr[0], top, x0 + xr[1], bottom))
        forest(ax, fr, diseases, lim, ticks, i == 0, tick_fs, label_fs, ms, clip=True)
        if i == 0:
            ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in order], fontsize=label_fs)
            for tl, d in zip(ax.get_yticklabels(), order):
                if d in bold:
                    tl.set_fontweight("bold")
        ax.grid(True, axis="x", color="#ececec", lw=0.6)
        ax.grid(False, axis="y")
        ax.set_xlabel(cap, fontsize=cap_fs, fontname=SERIF, labelpad=4)
        if i == 2:
            model_legend(ax, cap_fs - 1, loc="lower left")
    W, Hh = box[2] - box[0], box[3] - box[1]
    fig.legend(handles=[Line2D([], [], ls="none", marker="s", markerfacecolor="#555555", markeredgecolor="#555555",
                               markersize=7, label="filled: P < 0.05 (BH)"),
                        Line2D([], [], ls="none", marker="s", markerfacecolor="white", markeredgecolor="#555555",
                               markersize=7, label="open: n.s.;  \u2265: lower bound")],
               loc="upper left", bbox_to_anchor=(20 / W, 1 - (top + 722 - box[1]) / Hh), fontsize=cap_fs - 0.5,
               frameon=False, handletextpad=0.3, ncol=2, columnspacing=1.2)
    for letter, xp in (("B", 6), ("C", 640), ("D", 1225)):
        fig.text(xp / W, 1 - 4 / Hh, letter, fontsize=letter_fs, fontweight="bold", fontname=SERIF, va="top", ha="left")
    fig.text(205 / W, 1 - 10 / Hh, "SELECTA vs every baseline", fontsize=label_fs + 0.5, va="top", ha="left")
    fig.text(675 / W, 1 - 10 / Hh, "Per disease (30; bold: 13 most prevalent)", fontsize=label_fs + 0.5, va="top", ha="left")
    fig.text(1265 / W, 1 - 10 / Hh, "Cohort-size reduction", fontsize=label_fs + 0.5, va="top", ha="left")
    return fig


RELETTER_FIG4 = {"tspan937-9-8": "E", "tspan937-9-8-2": "F", "tspan937-9-8-2-9": "G",
                 "tspan937-9-8-5": "H", "tspan937-9-8-1": "I", "tspan937-9-8-15": "J"}


# ============================================================================= cohort reduction vs every baseline
RED_LIM = ((-30, 100), [0, 50, 100])


def reduction_vs_baseline_panel(ax, setting, labels_on, label_fs, tick_fs, ms):
    """Rows = baselines; per model: mean % cohort-size reduction at equal AUROC across diseases with
    95% bootstrap CI (reduction_vs_baselines_stats.csv); filled = Wilcoxon vs 0, BH-adjusted, P < 0.05;
    '\u2265' = at least half of the diseases are censored at the lower bound (SELECTA above the
    baseline over the whole range)."""
    r = pd.read_csv(os.path.join(STATISTICS, "reduction_vs_baselines_stats.csv"))
    r = r[r.setting == setting].rename(columns={"mean_reduction": "mean_diff"})
    r["p_adj"] = r["p_adj"].fillna(1.0)
    delta_by_model(ax, r, labels_on, label_fs, tick_fs, ms)
    from . import baseline_comparison as bcf
    labels = [lab for _, lab in bcf.BASELINES if lab in set(r.baseline)]
    pos = {lab: len(labels) - 1 - i for i, lab in enumerate(labels)}
    key = {"MLP": "mlp", "XGBoost": "xgboost", "EN": "en"}
    for row in r.itertuples():
        if row.n_censored >= row.n_diseases / 2:
            off = MODEL_STYLE[key[row.model]][3]
            ax.text(row.ci_lo - 2, pos[row.baseline] + off * 1.4, "\u2265", ha="right", va="center",
                    fontsize=tick_fs * 0.8, color=MODEL_STYLE[key[row.model]][2])
    ax.set_xlim(*RED_LIM[0])
    ax.set_xticks(RED_LIM[1])


# ============================================================================= Figure 3: SELECTA vs uniform only
def stars(p):
    return "n.s." if p >= 0.05 else "***" if p < 0.001 else "**" if p < 0.01 else "*"


def uniform_pvalues(setting):
    """BH-adjusted Wilcoxon P vs uniform, per column and model: per-disease % gains
    (baseline_comparison_stats.csv) for AUROC / AUPRC, cohort-size reduction vs 0
    (reduction_vs_baselines_stats.csv)."""
    from . import baseline_comparison as bcf
    st = bcf.stats_for(setting)
    st = st[st.baseline == "Uniform"]
    r = pd.read_csv(os.path.join(STATISTICS, "reduction_vs_baselines_stats.csv"))
    r = r[(r.setting == setting) & (r.baseline == "Uniform")]
    out = {}
    for col, metric in (("AUROC", "AUROC"), ("nAUPRC", "normalized-AUPRC")):
        out[col] = dict(zip(st[st.metric == metric].model, st[st.metric == metric].p_adj))
    out["red"] = dict(zip(r.model, r.p_adj))
    return out


def uniform_summary(setting):
    """Mean over diseases (95% bootstrap CI) and BH-adjusted Wilcoxon P vs uniform, per column and model:
    {column: {model: (mean, ci_lo, ci_hi, p_adj)}} -- the numbers behind the significance line."""
    from . import baseline_comparison as bcf
    st = bcf.stats_for(setting)
    st = st[st.baseline == "Uniform"]
    r = pd.read_csv(os.path.join(STATISTICS, "reduction_vs_baselines_stats.csv"))
    r = r[(r.setting == setting) & (r.baseline == "Uniform")]
    out = {}
    for col, metric in (("AUROC", "AUROC"), ("nAUPRC", "normalized-AUPRC")):
        s = st[st.metric == metric]
        out[col] = {m: (a, lo, hi, p) for m, a, lo, hi, p in zip(s.model, s.mean_diff, s.ci_lo, s.ci_hi, s.p_adj)}
    out["red"] = {m: (a, lo, hi, p) for m, a, lo, hi, p in zip(r.model, r.mean_reduction, r.ci_lo, r.ci_hi, r.p_adj)}
    return out


def summary_row(ax, summ, order, show_label, label_fs, ms, numbers=True, fmt="{:+.1f}%", num_fs=None):
    """Row under the diseases: mean over diseases per model (95% bootstrap CI); filled = P < 0.05 (BH), open = n.s.;
    the mean is printed at the right edge of the panel."""
    ax.set_ylim(-2.4, len(order) - 0.4)
    ax.axhline(-0.8, color="#9e9e9e", lw=0.9, zorder=1)
    for k in ("mlp", "xgboost", "en"):
        name, marker, color, off = MODEL_STYLE[k]
        if name not in summ:
            continue
        m, lo, hi, p = summ[name]
        y = -1.6 + off * 2.4
        ax.plot([lo, hi], [y, y], color=color, lw=2.4, solid_capstyle="butt", zorder=3)
        mk = "X" if marker == "x" else marker
        ax.scatter(m, y, marker=mk, s=(ms * 1.15) ** 2, facecolor=color if p < 0.05 else "white", edgecolor=color,
                   linewidths=1.6, zorder=4)
        if numbers:   # mean value next to its own CI, on the side with room
            x0_, x1_ = ax.get_xlim()
            span_ = x1_ - x0_
            if (max(m, hi) - x0_) / span_ < 0.7:
                ax.text(max(m, hi) + 0.03 * span_, y, fmt.format(m), ha="left", va="center",
                        fontsize=num_fs or label_fs * 0.72, color=color)
            else:
                ax.text(min(m, lo) - 0.03 * span_, y, fmt.format(m), ha="right", va="center",
                        fontsize=num_fs or label_fs * 0.72, color=color)
    ticks = list(ax.get_yticks())
    labels = [t.get_text() for t in ax.get_yticklabels()]
    ax.set_yticks(ticks + [-1.6])
    ax.set_yticklabels(labels + (["All diseases"] if show_label else [""]), fontsize=label_fs)
    if show_label:
        ax.get_yticklabels()[-1].set_fontweight("bold")


def fig3_rows():
    """Figure 3 rows: [cohort-size reduction vs every baseline] + per-disease [AUROC gain | AUPRC gain | cohort-size reduction at equal AUROC],
    SELECTA vs uniform, three models; per-model significance printed in each panel."""
    from matplotlib.lines import Line2D
    rows = [("fig3B", "prognosis_proteomics", (340, 822, 1965, 1508), (829.6, 1463.3), False, [(340, 822, 1965, 1508)]),
            ("fig3C", "prognosis_metabolomics", (340, 1512, 1965, 2195), (1522.4, 2156.2), False, [(340, 1512, 1965, 2195)]),
            ("fig3D", "stanford_neonatal", (340, 2197, 1994, 2745), (2205.2, 2585.5), True, [(340, 2197, 1994, 2745)])]
    xs = [(665, 890), (940, 1165), (1215, 1440)]
    xb = (1630, 1937)  # reduction vs every baseline (baseline labels on its left)
    caps = ["AUROC\nimprovement vs\nuniform (%)", "AUPRC\nimprovement vs\nuniform (%)",
            "Cohort-size reduction\nvs uniform at equal\nAUROC (%)"]
    fs, cap_fs, ms = 25, 23, 11   # larger than the submitted figure (Figure 3 layout edited by hand)
    panels = []
    for tag, setting, box, (y0, y1), with_caps, delete in rows:
        frames = [{k: improvement(setting, "AUROC") for k in MODEL_STYLE},
                  {k: improvement(setting, "normalized-AUPRC") for k in MODEL_STYLE},
                  {k: reduction(setting) for k in MODEL_STYLE}]
        diseases = sorted(frames[0]["mlp"].Disease.unique())
        order = sorted(diseases, reverse=True)
        pv = uniform_pvalues(setting)
        summ = uniform_summary(setting)
        fig = new_figure(box)
        for i, (fr, key) in enumerate(zip(frames, ("AUROC", "nAUPRC", "red"))):
            top = y0 + (95 if tag == "fig3B" else 45)  # room for the significance line (and legend in B)
            ax = px_axes(fig, box, (xs[i][0], top, xs[i][1], y1))
            lim, ticks = SHARED[key]
            if setting == "stanford_neonatal" and key in ("AUROC", "nAUPRC"):
                # neonatal gains vary much more: own x-axis covering every mean +/- SD (no clipping)
                d = fr["mlp"][fr["mlp"].method == "SELECTA"] if "method" in fr["mlp"] else fr["mlp"]
                lo = min(0, (d["mean"] - d["sd"].fillna(0)).min())
                hi = max(0, (d["mean"] + d["sd"].fillna(0)).max())
                pad = 0.04 * (hi - lo)
                lim = (lo - pad, hi + pad)
                ticks = nice_ticks(lim)
            forest(ax, fr, diseases, lim, ticks, i == 0, fs, fs, ms, clip=True)
            if i == 0:
                ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in order], fontsize=fs)
            ax.grid(True, axis="x", color="#ececec", lw=0.6)
            ax.grid(False, axis="y")
            summary_row(ax, summ[key], order, i == 0, fs, ms, fmt="{:.0f}%" if key == "red" else "{:+.1f}%")
            # significance per model: filled / open markers of the "All diseases" row (no header line)
            if with_caps:
                ax.set_xlabel(caps[i], fontsize=cap_fs, fontname=SERIF, labelpad=6)
        axb = px_axes(fig, box, (xb[0], top, xb[1], y1))
        reduction_vs_baseline_panel(axb, setting, True, fs * 0.9, fs, ms)
        axb.text(0.5, 1.012, "vs each baseline", transform=axb.transAxes, ha="center", va="bottom", fontsize=fs * 0.82)
        if with_caps:
            axb.set_xlabel("Cohort-size reduction vs\nbaseline at equal AUROC (%)", fontsize=cap_fs, fontname=SERIF, labelpad=6)
        if tag == "fig3B":
            h = [Line2D([], [], ls="none", marker=MODEL_STYLE[k][1], color=MODEL_STYLE[k][2], markersize=ms,
                        markeredgewidth=1.5, label=n) for k, n in (("mlp", "MLP"), ("xgboost", "XGBoost"), ("en", "ElasticNet"))]
            h += [Line2D([], [], ls="none", marker="s", markerfacecolor="#555555", markeredgecolor="#555555", markersize=ms - 1,
                         label="filled: P < 0.05 (BH)"),
                  Line2D([], [], ls="none", marker="s", markerfacecolor="white", markeredgecolor="#555555", markersize=ms - 1,
                         label="open: n.s."),
                  Line2D([], [], ls="none", marker="$\u2265$", color="#555555", markersize=ms, label="lower bound")]
            fig.legend(handles=h, loc="upper center", ncol=6, fontsize=fs * 0.9, frameon=False, handletextpad=0.2,
                       columnspacing=1.5, bbox_to_anchor=(((xs[0][0] + xb[1]) / 2 - box[0]) / (box[2] - box[0]),
                                                          1 - (y0 - 4 - box[1]) / (box[3] - box[1])))
        panels.append((tag, fig, box, delete, []))
    return {tag: fig for tag, fig, *_ in panels}


# ============================================================================= Figure 6B: real-time per-disease forest

RT_COLOR = {"SELECTA": "#77202E", "Variable Randomized Uncertainty": "#4FB0C6"}
RT_MARKER = {"SELECTA": "D", "Variable Randomized Uncertainty": "^"}


def fig6b_panel():
    """Figure 6B: per disease, SELECTA and uncertainty-based enrollment vs uniform enrollment:
    mean relative improvement (AUROC, normalized AUPRC) and cohort-size reduction at equal AUROC,
    cohort sizes >= 50 (paper_figures/online_al.py); bar = SD across cohort sizes. Panel-level
    disease-paired Wilcoxon P (BH) printed above each column."""
    from matplotlib.lines import Line2D
    rt = os.path.join(STATISTICS, "real_time")
    per = pd.read_csv(os.path.join(rt, "real_time_per_disease_fig6B.csv"))
    aulc_p = pd.read_csv(os.path.join(CROSS_TASK, "real_time_aulc_stats_v2.csv"))
    red_p = pd.read_csv(os.path.join(rt, "real_time_reduction_tests.csv"))
    unc = "Variable Randomized Uncertainty"
    pv = {}
    for q in ("AUROC", "AUPRC"):
        a = aulc_p[aulc_p.metric == q].set_index("comparison").p_adj
        pv[q] = {"SELECTA": a["SELECTA vs Random"], unc: a[f"{unc} vs Random"]}
    pv["reduction"] = dict(zip(red_p.target, red_p.p_adj))
    order = (per[(per.target == "SELECTA") & (per.quantity == "AUROC")].sort_values("mean").disease.tolist())
    pos = {d: i for i, d in enumerate(order)}
    box = (0, 815, 1646, 1547)
    xs = [(300, 700), (760, 1160), (1220, 1620)]
    y0, y1 = 925, 1415
    fs, cap_fs, ms = 20, 20, 9
    caps = ["AUROC\nimprovement vs\nuniform (%)", "AUPRC\nimprovement vs\nuniform (%)",
            "Cohort-size reduction\nvs uniform at equal\nAUROC (%)"]
    fig = new_figure(box)
    for i, q in enumerate(("AUROC", "AUPRC", "reduction")):
        ax = px_axes(fig, box, (xs[i][0], y0, xs[i][1], y1))
        sub = per[per.quantity == q]
        for t, off in (("SELECTA", 0.15), (unc, -0.15)):
            d = sub[sub.target == t]
            y = d.disease.map(pos) + off
            ax.errorbar(d["mean"], y, xerr=d["sd"], fmt="none", ecolor=RT_COLOR[t], alpha=0.55, elinewidth=1.4,
                        capsize=3, zorder=2)
            ax.scatter(d["mean"], y, marker=RT_MARKER[t], s=ms ** 2, color=RT_COLOR[t], edgecolor="white",
                       linewidths=0.6, zorder=3)
        lo = min(0, (sub["mean"] - sub["sd"]).min())
        hi = max(0, (sub["mean"] + sub["sd"]).max())
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xticks(nice_ticks((lo - pad, hi + pad)))
        ax.axvline(0, color="black", ls="--", lw=0.8, zorder=1)
        ax.set_ylim(-0.6, len(pos) - 0.4)
        ax.set_yticks(range(len(pos)))
        ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in order] if i == 0 else [], fontsize=fs)
        ax.tick_params(axis="x", labelsize=fs, length=4)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(caps[i], fontsize=cap_fs, fontname=SERIF, labelpad=6)
        for j, (t, name) in enumerate((("SELECTA", "SELECTA"), (unc, "Uncertainty"))):
            ax.text(0.25 + 0.5 * j, 1.012, f"{name} {stars(pv[q][t])}", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=fs * 0.85, color=RT_COLOR[t])
    h = [Line2D([], [], ls="none", marker=RT_MARKER[t], color=RT_COLOR[t], markersize=ms + 1, label=n)
         for t, n in (("SELECTA", "SELECTA"), (unc, "Uncertainty-based"))]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=fs, frameon=False, handletextpad=0.3,
               columnspacing=2.0, bbox_to_anchor=(((xs[0][0] + xs[2][1]) / 2) / box[2], 1 - (828 - box[1]) / (box[3] - box[1])))
    return fig


# ============================================================================= Figure 4 v7: A + B on top, C-H below


def fig4_b_top(box, label_fs, tick_fs, ms, cap_fs, letter_fs):
    """Fig 4B: SELECTA vs every baseline (multimodal): % gain in AUROC and AUPRC, cohort-size reduction,
    one shared y axis (baselines)."""
    from . import baseline_comparison as bcf
    from matplotlib.lines import Line2D
    st = bcf.stats_for("multimodal")
    x0, y0 = box[0], box[1]
    W, Hh = box[2] - box[0], box[3] - box[1]
    top, bot = y0 + 52, y0 + 300
    xs = [(735, 975), (1005, 1245), (1275, 1495)]
    fig = new_figure(box)
    for i, (metric, title) in enumerate((("AUROC", "% gain over baseline, AUROC"),
                                         ("normalized-AUPRC", "% gain over baseline, AUPRC"))):
        ax = px_axes(fig, box, (xs[i][0], top, xs[i][1], bot))
        sub = st[st.metric == metric]
        lo, hi = min(0, sub.ci_lo.min()), sub.ci_hi.max()
        lim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        delta_by_model(ax, sub, i == 0, label_fs, tick_fs, ms)
        ax.set_xlim(*lim)
        ax.set_xticks(nice_ticks(lim))
        ax.set_xlabel(f"{title}\n(SELECTA vs baseline)", fontsize=cap_fs, fontname=SERIF, labelpad=4)
    ax = px_axes(fig, box, (xs[2][0], top, xs[2][1], bot))
    reduction_vs_baseline_panel(ax, "multimodal", False, label_fs, tick_fs, ms)
    ax.set_xlabel("Cohort-size reduction vs\nbaseline at equal AUROC (%)", fontsize=cap_fs, fontname=SERIF, labelpad=4)
    h = [Line2D([], [], ls="none", marker=m_, color=MODEL_STYLE[kk][2], markersize=ms, label=n)
         for kk, n, m_ in (("mlp", "MLP", "o"), ("xgboost", "XGBoost", "X"), ("en", "EN", "s"))]
    h += [Line2D([], [], ls="none", marker="s", markerfacecolor="#555555", markeredgecolor="#555555", markersize=ms - 1,
                 label="filled: P < 0.05 (BH)"),
          Line2D([], [], ls="none", marker="s", markerfacecolor="white", markeredgecolor="#555555", markersize=ms - 1,
                 label="open: n.s."),
          Line2D([], [], ls="none", marker="$\u2265$", color="#555555", markersize=ms, label="lower bound")]
    fig.legend(handles=h, loc="upper center", ncol=6, fontsize=cap_fs - 0.5, frameon=False, handletextpad=0.2,
               columnspacing=1.0, bbox_to_anchor=(((xs[0][0] + xs[2][1]) / 2 - x0) / W, 1 - 6 / Hh))
    fig.text(10 / W, 1 - 2 / Hh, "B", fontsize=letter_fs, fontweight="bold", fontname=SERIF,
             va="top", ha="left")
    return fig


def supp_multimodal_per_disease():
    """Supplementary figure (was Figure 4C-D): per-disease AUROC gain, AUPRC gain and cohort-size reduction
    vs uniform, multimodal setting, 30 diseases (bold: 13 most prevalent); three equally spaced columns."""
    from matplotlib.lines import Line2D
    plt.rcParams.update(STYLE)
    flags = pd.read_excel(TABLES / "Supplementary_tables.xlsx", sheet_name="s18_prognosis_multimodal_reduct",
                          header=None).iloc[4:]
    flags[0] = flags[0].ffill()
    bold = set(flags[flags[6] == "yes"][0])
    frames = [({k: improvement("multimodal", "AUROC") for k in MODEL_STYLE}, SHARED["AUROC"],
               "AUROC\nimprovement vs\nuniform (%)"),
              ({k: improvement("multimodal", "normalized-AUPRC") for k in MODEL_STYLE}, ((-30, 60), [-25, 0, 25, 50]),
               "AUPRC\nimprovement vs\nuniform (%)"),
              ({k: reduction("multimodal") for k in MODEL_STYLE}, SHARED["red"],
               "Cohort-size reduction\nvs uniform at equal\nAUROC (%)")]
    diseases = sorted(frames[0][0]["mlp"].Disease.unique())
    order = sorted(diseases, reverse=True)
    summ = uniform_summary("multimodal")
    fig = plt.figure(figsize=(7.2, 8.6))
    left, w, gap, b, h = 0.25, 0.225, 0.03, 0.09, 0.86
    fs = 7.5
    for i, (fr, (lim, ticks), cap) in enumerate(frames):
        ax = fig.add_axes([left + i * (w + gap), b, w, h])
        forest(ax, fr, diseases, lim, ticks, i == 0, fs, fs, 4.2, clip=True)
        if i == 0:
            ax.set_yticklabels([SHORT_NAMES.get(d, d) for d in order], fontsize=fs)
            for tl, d in zip(ax.get_yticklabels(), order):
                if d in bold:
                    tl.set_fontweight("bold")
        ax.grid(True, axis="x", color="#ececec", lw=0.5)
        ax.grid(False, axis="y")
        key = ("AUROC", "nAUPRC", "red")[i]
        summary_row(ax, summ[key], order, i == 0, fs, 4.2, fmt="{:.0f}%" if key == "red" else "{:+.1f}%")
        if i == 0:
            for tl, d in zip(ax.get_yticklabels(), order):
                if d in bold:
                    tl.set_fontweight("bold")
        ax.set_xlabel(cap, fontsize=fs, labelpad=3)
    h_ = [Line2D([], [], ls="none", marker=MODEL_STYLE[k][1], color=MODEL_STYLE[k][2], markersize=4.5,
                 markeredgewidth=1.2, label=n) for k, n in (("mlp", "MLP"), ("xgboost", "XGBoost"), ("en", "EN"))]
    fig.legend(handles=h_, loc="upper center", ncol=3, fontsize=fs, frameon=False, bbox_to_anchor=(0.6, 0.995))
    out = os.path.join(STATISTICS, "multimodal", "Fig_supp_multimodal_per_disease")
    for ext in ("svg", "png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None, bbox_inches=None)
    plt.close(fig)
    print("  wrote", out)


def method_legend(box, fs):
    """Fig 2B shared legend (was matplotlib DejaVu outlines), redrawn in Arial."""
    from matplotlib.lines import Line2D
    from .legacy.style import PALETTE
    fig = new_figure(box)
    order = ["SELECTA", "Uniform", "PSM-SELECTA", "PSM-Uniform", "Coreset", "Entropy", "Badge"]
    h = [Line2D([], [], color=PALETTE[m], lw=2.2, label=m) for m in order]
    fig.legend(handles=h, loc="center", ncol=4, fontsize=fs, frameon=False, handlelength=2.0, columnspacing=1.6)
    return fig


def design_legend(box, fs):
    """Fig 4 design legend (solid SELECTA / dashed Uniform), redrawn in Arial."""
    from matplotlib.lines import Line2D
    from .legacy.style import PALETTE
    fig = new_figure(box)
    h = [Line2D([], [], color=PALETTE["Uniform"], lw=1.4, ls="--", label="Uniform"),
         Line2D([], [], color=PALETTE["SELECTA"], lw=1.4, label="SELECTA")]
    fig.legend(handles=h, loc="center left", fontsize=fs, frameon=False, handlelength=2.0)
    return fig


# ============================================================================= full build
FINAL = {"Figure1": "figure1_arial", "Figure2": "figure2_v7", "Figure3": "figure3_v10", "Figure4": "figure4_v7",
         "Figure5": "figure5_arial", "Figure6": "figure6_v2"}


# ============================================================================= Figure 2F: performance in women
def female_subgroup_panel(box, rects, tick_fs=13, label_fs=14, title_fs=15, letter="F", all_xlabels=False, p_fs=None):
    """Female-subgroup AUROC (top) and AUPRC (bottom) on the held-out test set, models trained on uniform vs
    SELECTA cohorts of the diagnosis setting (10 diseases, fold 0; data/intermediary_results/performance_in_women_*.csv).
    Lines pair a disease; bar = mean over diseases; P = disease-paired two-sided Wilcoxon, BH-adjusted across the three models."""
    from .legacy.style import PALETTE
    per = pd.read_csv(INTERMEDIARY / "performance_in_women_per_disease.csv")
    st = pd.read_csv(INTERMEDIARY / "performance_in_women_stats.csv")
    st = st[st.comparison == "female"].copy()
    from paper_figures.multiplicity import p_adjust
    st["p"] = st.groupby("metric").p.transform(p_adjust)          # BH across the three models within each metric
    st = st.set_index(["ml_model", "metric"]).p
    fig = new_figure(box)
    W, H = box[2] - box[0], box[3] - box[1]
    models = ["EN", "XGBoost", "MLP"]
    for k, (metric, rect) in enumerate(zip(("AUROC", "AUPRC"), rects)):
        ax = px_axes(fig, box, rect)
        col = f"{metric}_female"
        for i, m in enumerate(models):
            piv = per[per.ml_model == m].pivot(index="disease", columns="arm", values=col)
            xu, xs = 3 * i, 3 * i + 1
            for _, r in piv.iterrows():
                ax.plot([xu, xs], [r["Uniform"], r["SELECTA"]], color="#cfcfcf", lw=0.7, zorder=1)
            for x, arm in ((xu, "Uniform"), (xs, "SELECTA")):
                ax.scatter(np.full(len(piv), x), piv[arm], s=26, facecolor="white", edgecolor=PALETTE[arm],
                           linewidth=1.3, zorder=3)
                ax.plot([x - 0.32, x + 0.32], [piv[arm].mean()] * 2, color=PALETTE[arm], lw=2.6, zorder=4)
            p = st[(m, metric)]
            ax.text(xu + 0.5, 1.02, f"P = {p:.3f}" if p >= 0.001 else f"P = {p:.1e}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=p_fs or tick_fs * 0.85, color="#3a3a3a")
        ax.set_xticks([3 * i + 0.5 for i in range(len(models))])
        ax.set_xticklabels(models if (k == 1 or all_xlabels) else [], fontsize=tick_fs)
        ax.set_xlim(-0.7, 3 * len(models) - 1.3)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", labelsize=tick_fs)
        ax.set_ylabel(f"{metric} in women ↑", fontsize=label_fs)
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker="o", mfc="white", mec=PALETTE[a], mew=1.3, ms=7, label=a)
         for a in ("Uniform", "SELECTA")]
    fig.legend(handles=h, loc="upper left", ncol=2, frameon=False, fontsize=tick_fs, handletextpad=0.2,
               columnspacing=0.8, bbox_to_anchor=(46 / W, 1 - 34 / H))
    fig.text(52 / W, 1 - 12 / H, "Performance in women", fontsize=title_fs, va="top", ha="left")
    fig.text(10 / W, 1 - 4 / H, letter, fontsize=27, fontweight="bold", fontname=SERIF, va="top", ha="left")
    return fig


# ============================================================================= Supplementary: cohort-size reduction, all tasks
REDUCTION_TASKS = [("diagnosis", "Diagnosis\n(proteomics)"), ("prognosis_proteomics", "Prognosis\n(proteomics)"),
                   ("prognosis_metabolomics", "Prognosis\n(metabolomics)"), ("stanford_neonatal", "Neonatal\n(metabolites)"),
                   ("multimodal", "Multimodal\n(EHR + proteomics)")]


def reduction_table_values(setting):
    """Per-disease reductions as written in the Supplementary Tables workbook, in the workbook's row order
    (the order the table CIs bootstrap over), with the multimodal high-prevalence flag.
    Returns {model: [(disease, value, high_prevalence)]}; flat-curve exclusions ("NA") are left out."""
    import openpyxl
    from .supplementary_tables import SHEETS
    ws = openpyxl.load_workbook(TABLES / "Supplementary_tables.xlsx", data_only=False)[SHEETS[setting][1]]
    disease, out, flags = None, {}, {}
    for row in range(5, ws.max_row + 1):
        a, model, val = ws.cell(row, 1).value, ws.cell(row, 2).value, ws.cell(row, 3).value
        disease = str(a) if a is not None else disease
        if model is None or disease.startswith(("MEAN", "MAX")):
            continue
        if ws.cell(row, 7).value == "yes":
            flags[disease] = True
        elif ws.cell(row, 8).value == "yes":
            flags[disease] = False
        if isinstance(val, (int, float)):
            out.setdefault(model, []).append((disease, float(val), flags.get(disease)))
    return out


def supp_reduction_all_tasks():
    """Supplementary figure: cohort-size reduction at equal AUROC relative to uniform sampling, every task.
    Circles: one disease (flat-curve exclusions left out); diamond: mean over diseases; bar: 95% bootstrap CI
    over diseases (10,000 resamples, seed 0, as in Tables S10-S18). Multimodal: mean and CI over the 13 most
    prevalent diseases (filled circles), as in the text; the other 17 are open circles. P-value: one-sample
    Wilcoxon signed-rank test of the per-disease reduction values against 0 (is the reduction significantly
    different from no reduction at all), the same test convention used throughout this codebase."""
    from matplotlib.lines import Line2D
    from scipy.stats import wilcoxon
    plt.rcParams.update(STYLE)
    fs = 7
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 3.6), sharey=True)
    models = [("EN", "en"), ("XGBoost", "xgboost"), ("MLP", "mlp")]
    rng = np.random.RandomState(0)
    summary = []
    for ax, (setting, title) in zip(axes, REDUCTION_TASKS):
        vals = reduction_table_values(setting)
        for i, (name, key) in enumerate(models):
            rows = vals.get(name, [])
            color = MODEL_STYLE[key][2]
            v = np.array([r[1] for r in rows])
            hp = np.array([bool(r[2]) for r in rows]) if setting == "multimodal" else np.ones(len(v), bool)
            x = i + (rng.rand(len(v)) - 0.5) * 0.32
            ax.scatter(x[hp], v[hp], s=13, facecolor=color if setting == "multimodal" else "white", edgecolor=color,
                       linewidths=0.9, zorder=3, alpha=0.9)
            ax.scatter(x[~hp], v[~hp], s=11, facecolor="white", edgecolor=color, linewidths=0.7, zorder=2, alpha=0.6)
            w = v[hp]
            m = w.mean()
            lo, hi = np.percentile(np.random.default_rng(0).choice(w, (10000, len(w))).mean(1), [2.5, 97.5])
            try:
                p = wilcoxon(w).pvalue if len(w) >= 3 and np.any(w != 0) else np.nan
            except ValueError:
                p = np.nan
            p_str = "n.a." if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")
            ax.plot([i + 0.3] * 2, [lo, hi], color=color, lw=1.6, zorder=4)
            ax.scatter(i + 0.3, m, marker="D", s=26, color=color, zorder=5)
            summary.append({"task": setting, "model": name, "n": len(w), "mean": m, "ci_lo": lo, "ci_hi": hi,
                            "p_wilcoxon_vs_0": p})
            ax.text(i + 0.05, -0.20, (f"{m:.1f}%" if abs(m) < 1 else f"{m:.0f}%") + f"\n[{lo:.0f}, {hi:.0f}]"
                    + f"\nP={p_str}",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=fs - 1.3, color=color)
        n_dis = max(len(vals.get(n, [])) for n, _ in models)
        ns = "13 most prevalent of 30" if setting == "multimodal" else f"n = {n_dis}"
        ax.set_title(f"{title}\n{ns}", fontsize=fs, pad=4)
        ax.axhline(0, color="black", ls="--", lw=0.6, zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for n, _ in models], fontsize=fs - 0.5)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.tick_params(axis="y", labelsize=fs)
        ax.set_xlim(-0.5, 2.6)
        ax.grid(True, axis="y", color="#ececec", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cohort-size reduction at equal AUROC\nvs uniform sampling (%)", fontsize=fs)
    h = [Line2D([], [], ls="none", marker="o", mfc="white", mec="#555555", ms=4, label="disease"),
         Line2D([], [], ls="none", marker="D", color="#555555", ms=4, label="mean, 95% bootstrap CI"),
         Line2D([], [], ls="none", marker="o", color="#555555", ms=4, label="multimodal: 13 most prevalent")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=fs, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.82, bottom=0.33, wspace=0.12)
    out = FIGURES / "Supplementary_Figure_cohort_reduction_all_tasks"
    ensure(FIGURES)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    s = pd.DataFrame(summary)
    s.to_csv(FIGURES / "Supplementary_Figure_cohort_reduction_all_tasks_values.csv", index=False)
    print("  wrote", out)
    return s


# ============================================================================= Supplementary: one summary figure per task
TASK_TITLES = {"diagnosis": "Diagnosis (UK Biobank proteomics)", "prognosis_proteomics": "Prognosis (UK Biobank proteomics)",
               "prognosis_metabolomics": "Prognosis (UK Biobank metabolomics)",
               "stanford_neonatal": "Neonatal (Stanford metabolites)", "multimodal": "Multimodal (UK Biobank EHR + proteomics)"}
CEILING_FILES = {"diagnosis": "diagnosis", "prognosis_proteomics": "prognosis_proteomics",
                 "prognosis_metabolomics": "prognosis_metabolomics", "stanford_neonatal": "stanford_neonatal_metabolites",
                 "multimodal": "multimodal_ehr_proteomics"}
CURVE_ORDER = ["Badge", "Entropy", "Coreset", "PSM-Uniform", "PSM-SELECTA", "Stratified", "Uniform", "SELECTA"]
CURVE_LABEL = {"Badge": "BADGE", "PSM-Uniform": "Uniform-PSM", "PSM-SELECTA": "SELECTA-PSM", "Stratified": "Age/sex stratified"}
TASK_MODELS = [("EN", "en"), ("XGBoost", "xgboost"), ("MLP", "mlp")]


def task_mean_curves(setting):
    """Mean learning curve over diseases per model x method x metric (fold-averaged, trimmed, 50 < N <= 500),
    limited to cohort sizes every disease reaches; mean and 95% CI (normal approximation) across diseases.
    The age/sex-stratified arm is on its own grid (every 30 patients from 50)."""
    from . import baseline_comparison as bcf
    from .legacy.learning_curves import trim_to_rounds_in_all_folds
    from .paths import DISEASE_RENAME, LEGACY_RENAME
    rows = []
    for key, df in load_cache(setting).items():
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500) & df.method.isin(CURVE_ORDER)]
        for met in ("AUROC", "normalized-AUPRC"):
            c = df.groupby(["method", "Disease", "Number of samples"])[met].mean().reset_index()
            c.columns = ["method", "disease", "n", "value"]
            c["model"], c["metric"] = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}[key], met
            rows.append(c)
    strat_path = INTERMEDIARY / bcf.STRATIFIED_FILES[setting]
    if strat_path.exists():
        st = pd.read_csv(strat_path).dropna(subset=["disease", "ml_model"])
        st["disease"] = st["disease"].replace(bcf.NAME_MAP)
        st["normalized-AUPRC"] = st["AUPRC"] / st["prevalence"]
        st = st[(st.cohort_size >= 50) & (st.cohort_size <= 500)]
        for met in ("AUROC", "normalized-AUPRC"):
            c = st.groupby(["ml_model", "disease", "cohort_size"])[met].mean().reset_index()
            c.columns = ["model", "disease", "n", "value"]
            c["method"], c["metric"] = "Stratified", met
            rows.append(c)
    # else: age/sex-stratified baseline not yet computed for this setting (only "diagnosis" has it) --
    # the curve/gain panels below just won't have a "Stratified" line for it.
    c = pd.concat(rows, ignore_index=True)
    # keep cohort sizes reached by at least 80% of the diseases (low-prevalence diseases run out of cases early)
    n_dis = c.groupby("model").disease.nunique()
    reach = c[c.method == "Uniform"].groupby(["model", "n"]).disease.nunique().reset_index(name="k")
    ok = reach[reach.k >= 0.8 * reach.model.map(n_dis)]
    cap = ok.groupby("model").n.max()
    c = c[c.n <= c.model.map(cap)]
    g = c.groupby(["model", "metric", "method", "n"]).value
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["half"] = 1.96 * out["std"] / np.sqrt(out["count"])
    return out


def task_gain_vs(setting, reference):
    """Per disease x model: SELECTA's gain over `reference` ("Uniform" or "Stratified"), AUROC and normalized AUPRC,
    original definition (mean over cohort sizes of (SELECTA / reference - 1) x 100 on the raw fold-averaged curves,
    as Tables S9-S17); the stratified arm is compared at the cohort sizes of its own grid."""
    from . import baseline_comparison as bcf
    from .legacy.learning_curves import trim_to_rounds_in_all_folds
    from .paths import DISEASE_RENAME, LEGACY_RENAME
    names = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}
    curves = []
    for key, df in load_cache(setting).items():
        df = df.copy()
        df["method"] = df["method"].replace(LEGACY_RENAME)
        df["Disease"] = df["Disease"].replace(DISEASE_RENAME)
        df = trim_to_rounds_in_all_folds(df)
        df = df[(df["Number of samples"] > 50) & (df["Number of samples"] <= 500) & df.method.isin(["SELECTA", "Uniform"])]
        for met in ("AUROC", "normalized-AUPRC"):
            c = df.groupby(["method", "Disease", "Number of samples"])[met].mean().reset_index()
            c.columns = ["method", "disease", "n", "value"]
            c["model"], c["metric"] = names[key], met
            curves.append(c)
    if reference == "Stratified":
        try:
            st = pd.read_csv(INTERMEDIARY / bcf.STRATIFIED_FILES[setting]).dropna(subset=["disease", "ml_model"])
        except (KeyError, FileNotFoundError):
            return pd.DataFrame(columns=["model", "metric", "disease", "gain"])
        st["disease"] = st["disease"].replace(bcf.NAME_MAP)
        st["normalized-AUPRC"] = st["AUPRC"] / st["prevalence"]
        st = st[(st.cohort_size > 50) & (st.cohort_size <= 500)]
        for met in ("AUROC", "normalized-AUPRC"):
            c = st.groupby(["ml_model", "disease", "cohort_size"])[met].mean().reset_index()
            c.columns = ["model", "disease", "n", "value"]
            c["method"], c["metric"] = "Stratified", met
            curves.append(c)
    c = pd.concat(curves, ignore_index=True)
    piv = c.pivot_table(index=["model", "metric", "disease", "n"], columns="method", values="value")
    if reference not in piv.columns:
        return pd.DataFrame(columns=["model", "metric", "disease", "gain"])
    rel = ((piv["SELECTA"] / piv[reference] - 1) * 100).dropna()
    return rel.groupby(level=["model", "metric", "disease"]).mean().rename("gain").reset_index()


def supp_task_summary(setting):
    """Supplementary figure, one per task: (a) mean learning curves of every method for each model, AUROC and
    AUPRC; (b) % gain over each method, SELECTA vs method; (c) cohort-size reduction at equal AUROC vs
    uniform; (d) share of the full-cohort ceiling reached with <= 500 patients, uniform vs SELECTA;
    (e) SELECTA's gain over uniform and over the age/sex-stratified design (% gain, cohort-size reduction)."""
    from scipy.stats import wilcoxon
    from matplotlib.lines import Line2D
    from . import baseline_comparison as bcf
    from .legacy.style import PALETTE
    plt.rcParams.update(STYLE)
    fs = 6.5
    colors = {**PALETTE, "Stratified": bcf.COLORS["Stratified"]}
    curves = task_mean_curves(setting)
    st = bcf.stats_for(setting)
    fig = plt.figure(figsize=(7.2, 11.0))
    gs = fig.add_gridspec(6, 6, height_ratios=[1, 1, 1.15, 1.0, 0.9, 1.05], hspace=0.95, wspace=1.1,
                          left=0.14, right=0.98, top=0.935, bottom=0.06)

    def letter(ax, s):  # panel letter at the figure's left edge, level with the top of the axes
        pos = ax.get_position()
        fig.text(0.01 if pos.x0 < 0.3 else pos.x0 - 0.075, pos.y1 + 0.012, s, fontsize=10, fontweight="bold",
                 va="bottom", ha="left")
    # (a) learning curves
    for r, (met, mlab) in enumerate((("AUROC", "AUROC"), ("normalized-AUPRC", "Normalized AUPRC"))):
        for c, (name, _) in enumerate(TASK_MODELS):
            ax = fig.add_subplot(gs[r, 2 * c:2 * c + 2])
            sub = curves[(curves.model == name) & (curves.metric == met)]
            for m in CURVE_ORDER:
                d = sub[sub.method == m].sort_values("n")
                if d.empty:
                    continue
                lw = 1.6 if m == "SELECTA" else 1.0
                ax.plot(d.n, d["mean"], color=colors[m], lw=lw, ls="--" if m == "Stratified" else "-",
                        marker="o" if m == "Stratified" else None, ms=2, zorder=3 if m == "SELECTA" else 2)
            ax.set_title(name if r == 0 else "", fontsize=fs + 0.5)
            ax.set_ylabel(f"{mlab}\n(mean over diseases)" if c == 0 else "", fontsize=fs)
            ax.set_xlabel("Cohort size" if r == 1 else "", fontsize=fs)
            ax.tick_params(labelsize=fs - 0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0 and c == 0:
                letter(ax, "a")
    present = [m for m in CURVE_ORDER[::-1] if m in set(curves.method)]
    fig.legend(handles=[Line2D([], [], color=colors[m], lw=1.6 if m == "SELECTA" else 1.0,
                               ls="--" if m == "Stratified" else "-", label=CURVE_LABEL.get(m, m)) for m in present],
               loc="upper center", ncol=len(present), fontsize=fs, frameon=False, bbox_to_anchor=(0.54, 0.975),
               handlelength=1.6, columnspacing=1.0)
    # (b) % gain over every method
    for i, (met, mlab) in enumerate((("AUROC", "AUROC"), ("normalized-AUPRC", "AUPRC"))):
        ax = fig.add_subplot(gs[2, 2 * i:2 * i + 2])
        sub = st[st.metric == met]
        delta_by_model(ax, sub, i == 0, fs, fs - 0.5, 4.5)
        lo, hi = min(0, sub.ci_lo.min()), sub.ci_hi.max()
        lim = (lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_xlim(*lim)
        ax.set_xticks(nice_ticks(lim))
        ax.set_xlabel(f"{mlab}: % gain over method\n(SELECTA vs method)", fontsize=fs)
        if i == 0:
            letter(ax, "b")
    # (c) cohort-size reduction vs uniform
    ax = fig.add_subplot(gs[2, 4:6])
    vals = reduction_table_values(setting)
    rng = np.random.RandomState(0)
    for i, (name, key) in enumerate(TASK_MODELS):
        rows = vals.get(name, [])
        v = np.array([r[1] for r in rows])
        hp = np.array([bool(r[2]) for r in rows]) if setting == "multimodal" else np.ones(len(v), bool)
        color = MODEL_STYLE[key][2]
        ax.scatter(i + (rng.rand(len(v)) - 0.5) * 0.3, v, s=8, facecolor=np.where(hp, color, "white"), edgecolor=color,
                   linewidths=0.7, zorder=3)
        w = v[hp]
        lo, hi = np.percentile(np.random.default_rng(0).choice(w, (10000, len(w))).mean(1), [2.5, 97.5])
        ax.plot([i + 0.28] * 2, [lo, hi], color=color, lw=1.4)
        ax.scatter(i + 0.28, w.mean(), marker="D", s=18, color=color, zorder=4)
        ax.text(i, 1.01, f"{w.mean():.0f}%", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=fs - 0.5, color=color)
    ax.axhline(0, color="black", ls="--", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for n, _ in TASK_MODELS], fontsize=fs)
    ax.set_ylabel("Cohort-size reduction vs\nuniform at equal AUROC (%)", fontsize=fs)
    ax.tick_params(labelsize=fs - 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    if setting == "multimodal":
        ax.set_title("filled: 13 most prevalent (mean)", fontsize=fs - 0.5, pad=10)
    letter(ax, "c")
    # (d) full-cohort ceiling
    ceil = pd.read_csv(INTERMEDIARY / f"full_cohort_pct_by_model_{CEILING_FILES[setting]}.csv")
    for i, met in enumerate(("AUROC", "AUPRC")):
        ax = fig.add_subplot(gs[3, 2 * i:2 * i + 2])
        for j, (name, key) in enumerate(TASK_MODELS):
            d = ceil[(ceil.ml_model == name) & (ceil.metric == met)].pivot(index="disease", columns="arm",
                                                                          values="pct_of_full_cohort").dropna()
            if d.empty or not {"Uniform", "SELECTA"} <= set(d.columns):  # no full-cohort run for this model
                continue
            xu, xs_ = 3 * j, 3 * j + 1
            for _, r_ in d.iterrows():
                ax.plot([xu, xs_], [r_["Uniform"], r_["SELECTA"]], color="#cfcfcf", lw=0.5, zorder=1)
            for x, arm in ((xu, "Uniform"), (xs_, "SELECTA")):
                ax.scatter(np.full(len(d), x), d[arm], s=8, facecolor="white", edgecolor=PALETTE[arm], linewidths=0.8,
                           zorder=3)
                ax.plot([x - 0.3, x + 0.3], [d[arm].mean()] * 2, color=PALETTE[arm], lw=1.8, zorder=4)
            p = wilcoxon(d["SELECTA"], d["Uniform"]).pvalue if len(d) >= 3 else np.nan
            ax.text(xu + 0.5, 1.01, f"P = {p:.3f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=fs - 1)
        ax.axhline(100, color="black", ls=":", lw=0.6)
        ax.set_xticks([3 * j + 0.5 for j in range(3)])
        ax.set_xticklabels([n for n, _ in TASK_MODELS], fontsize=fs)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(labelsize=fs - 0.5)
        ax.set_ylabel(f"{met} with ≤ 500 patients\n(% of full cohort)", fontsize=fs)
        ax.spines[["top", "right"]].set_visible(False)
        n_d = ceil[ceil.metric == met].disease.nunique()
        ax.set_title(f"Full-cohort ceiling, {met} (n = {n_d})", fontsize=fs, pad=10)
        if i == 0:
            letter(ax, "d")
    ax = fig.add_subplot(gs[3, 4:6])
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", mfc="white", mec=PALETTE[a], ms=4, label=a)
                       for a in ("Uniform", "SELECTA")] + [Line2D([], [], color="black", ls=":", lw=0.6,
                                                                   label="full-cohort model (100%)")],
              loc="center left", fontsize=fs, frameon=False)
    # (e) gains over uniform and over the age/sex-stratified design
    gain = {ref: task_gain_vs(setting, ref) for ref in ("Uniform", "Stratified")}
    red = bcf.reduction_vs_baselines(setting)
    red_ref = {"Uniform": red[red.baseline == "Uniform"], "Stratified": red[red.baseline == "Age/sex stratified"]}
    blocks = [("AUROC improvement (%)", "gain", "AUROC"), ("AUPRC improvement (%)", "gain", "normalized-AUPRC"),
              ("Cohort-size reduction at equal AUROC (%)", "red", None)]
    for b, (xlab, kind, met) in enumerate(blocks):
        ax = fig.add_subplot(gs[4, 2 * b:2 * b + 2])
        for y, ref in enumerate(("Stratified", "Uniform")):
            for name, key in TASK_MODELS:
                _, marker, color, off = MODEL_STYLE[key]
                if kind == "gain":
                    v = gain[ref][(gain[ref].model == name) & (gain[ref].metric == met)].gain.values
                else:
                    v = red_ref[ref][red_ref[ref].model == name].reduction.values
                if len(v) == 0:
                    continue
                lo, hi = np.percentile(np.random.default_rng(0).choice(v, (10000, len(v))).mean(1), [2.5, 97.5])
                yy = y + off * 1.3
                ax.plot([lo, hi], [yy, yy], color=color, lw=1.2, alpha=0.7)
                ax.scatter(v.mean(), yy, marker=marker, s=22, color=color, linewidths=1.2, zorder=3)
        ax.axvline(0, color="black", ls="--", lw=0.6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["vs age/sex\nstratified", "vs uniform"] if b == 0 else [], fontsize=fs)
        ax.set_ylim(-0.6, 1.6)
        ax.tick_params(labelsize=fs - 0.5)
        ax.set_xlabel(xlab, fontsize=fs)
        ax.spines[["top", "right"]].set_visible(False)
        if b == 0:
            letter(ax, "e")
    ax.legend(handles=[Line2D([], [], ls="none", marker=MODEL_STYLE[k][1], color=MODEL_STYLE[k][2], ms=4.5, mew=1.2,
                              label=n) for n, k in TASK_MODELS],
              loc="lower right", ncol=3, fontsize=fs - 0.5, frameon=False, bbox_to_anchor=(1.0, 1.0))
    # (f) the numbers cited in the text, with their P values
    ax = fig.add_subplot(gs[5, :])
    ax.axis("off")
    letter(ax, "f")
    fp = lambda p: f"P = {p:.3f}" if p >= 0.001 else f"P = {p:.1e}"
    rs = pd.read_csv(STATISTICS / "reduction_vs_baselines_stats.csv")
    rs = rs[rs.setting == setting]
    label_ref = {"Uniform": "Uniform", "Stratified": "Age/sex stratified"}
    cells, rows_lab = [], []
    for met, mlab in (("AUROC", "AUROC gain"), ("normalized-AUPRC", "AUPRC gain")):
        for ref in ("Uniform", "Stratified"):
            row = []
            for name, _ in TASK_MODELS:
                v = gain[ref][(gain[ref].model == name) & (gain[ref].metric == met)].gain
                pv = st[(st.metric == met) & (st.model == name) & (st.baseline == label_ref[ref])].p_adj
                row.append(f"{v.mean():.1f} \u00b1 {v.std(ddof=1):.1f}%   {fp(pv.iloc[0])}" if len(pv) else "")
            cells.append(row)
            rows_lab.append(f"{mlab} vs {label_ref[ref].lower()}")
    for ref in ("Uniform", "Stratified"):
        row = []
        for name, _ in TASK_MODELS:
            r_ = rs[(rs.model == name) & (rs.baseline == label_ref[ref])]
            row.append(f"{r_.mean_reduction.iloc[0]:.0f}% [{r_.ci_lo.iloc[0]:.0f}, {r_.ci_hi.iloc[0]:.0f}]   "
                       f"{fp(r_.p_adj.iloc[0])}" if len(r_) else "")
        cells.append(row)
        rows_lab.append(f"Cohort-size reduction vs {label_ref[ref].lower()}")
    if setting == "multimodal":  # the text reports AUPRC gains and reductions over the 13 most prevalent diseases
        hp = {d for m_ in vals.values() for d, _, f_ in m_ if f_}
        row_g, row_r = [], []
        for name, _ in TASK_MODELS:
            g_ = gain["Uniform"][(gain["Uniform"].model == name) & (gain["Uniform"].metric == "normalized-AUPRC")]
            g_ = g_[g_.disease.isin(hp)]
            row_g.append(f"{g_.gain.mean():.1f} \u00b1 {g_.gain.std(ddof=1):.1f}%   "
                         f"{fp(wilcoxon(g_.gain).pvalue)}\u2020")
            w = np.array([r[1] for r in vals.get(name, []) if r[2]])
            lo, hi = np.percentile(np.random.default_rng(0).choice(w, (10000, len(w))).mean(1), [2.5, 97.5])
            row_r.append(f"{w.mean():.0f}% [{lo:.0f}, {hi:.0f}]   {fp(wilcoxon(w).pvalue)}\u2020")
        cells += [row_g, row_r]
        rows_lab += ["AUPRC gain vs uniform (13 most prev.)", "Reduction vs uniform (13 most prev.)"]
    tab = ax.table(cellText=cells, rowLabels=rows_lab, colLabels=[n for n, _ in TASK_MODELS], loc="center",
                   cellLoc="center", rowLoc="right", colLoc="center", bbox=(0.33, 0.0, 0.67, 1.0))
    tab.auto_set_font_size(False)
    tab.set_fontsize(fs)
    for (r, c), cell in tab.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_text_props(fontweight="bold")
    ax.text(0.0, -0.06, "Gains: mean relative improvement across cohort sizes, mean \u00b1 SD across diseases; P: Wilcoxon signed-rank test "
            "of the per-disease % gains, BH-adjusted across the seven baselines. Reduction: mean [95% bootstrap CI]; P: Wilcoxon vs 0, "
            "BH-adjusted. Age/sex reduction includes lower bounds where SELECTA starts above the baseline's maximum."
            + (" \u2020 Uncorrected Wilcoxon over the 13 most prevalent diseases." if setting == "multimodal" else "")
            + " Curves: cohort sizes reached by at least 80% of the diseases.",
            transform=ax.transAxes, fontsize=fs - 1, va="top", ha="left", wrap=True)
    fig.suptitle(TASK_TITLES[setting], fontsize=9, fontweight="bold", y=0.995)
    ensure(FIGURES)
    out = FIGURES / f"Supplementary_Figure_task_summary_{setting}"
    for ext in ("svg", "png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("  wrote", out)
    return out
