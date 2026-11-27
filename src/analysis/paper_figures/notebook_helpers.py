"""Helpers for the figure sections of the analysis notebooks (src/analysis/NN_*.ipynb).

- ``require`` / ``run_step``: check that the statistics written by ``python -m paper_figures <step>`` exist and run
  the missing steps.
- ``save_panel``: save a panel as SVG, PDF and PNG in src/analysis/figures/ and show it.
- ``show_png`` / ``show_svg`` / ``show_fig``: display images inline at a moderate size.
- ``gain_summary`` / ``reduction_summary`` / ``baseline_table``: per-model numbers cited in the text.
- ``same_values``: compare two tables (used where a cell recomputes a statistic read from a file).
"""
import argparse
import io
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ROOT, INTERMEDIARY, FIGURES, OUT, STATISTICS, SETTINGS, CROSS_TASK, TABLES, ensure

MODEL_NAMES = {"mlp": "MLP", "xgboost": "XGBoost", "en": "EN"}


# ----------------------------------------------------------------------------- pipeline steps
def step_outputs(step, settings=tuple(SETTINGS)):
    """Files whose presence shows that a pipeline step has run."""
    if step == "curves":
        return [STATISTICS / s / f for s in settings for f in ("_improvement_stats_AUROC.csv",
                                                           "_improvement_stats_normalized-AUPRC.csv",
                                                           "_reduction_stats_AUROC.csv",
                                                           "_reduction_excluded_AUROC.csv")]
    if step == "aulc":
        return [STATISTICS / s / f for s in settings for f in ("aulc_tests_raw.csv", "aulc_per_disease_raw.csv")]
    if step == "baselines":
        return [STATISTICS / "baseline_comparison_stats.csv", STATISTICS / "reduction_vs_baselines_stats.csv"]
    if step == "realtime":
        return [CROSS_TASK / "real_time_aulc_stats_v2.csv", STATISTICS / "real_time" / "real_time_per_disease_fig6B.csv",
                STATISTICS / "real_time" / "real_time_reduction_tests.csv"]
    if step == "tables":
        return [TABLES / "Supplementary_tables.xlsx"]
    if step == "sensitivity":
        return [CROSS_TASK / "smoothing_sensitivity.csv", CROSS_TASK / "mixed_model_sensitivity.csv"]
    raise ValueError(step)


def _rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def step_done(step, settings=tuple(SETTINGS)):
    return all(p.exists() for p in step_outputs(step, settings))


def run_step(step, settings=tuple(SETTINGS)):
    """Run one step of ``python -m paper_figures`` in this process."""
    from .__main__ import STEPS
    ensure(OUT)
    t0 = time.time()
    print(f"========== {step}")
    STEPS[step](argparse.Namespace(settings=list(settings), manuscript=None))
    print(f"========== {step} done in {time.time() - t0:.0f} s")


def require(steps, run_missing=True, force=False, settings=tuple(SETTINGS)):
    """Check the outputs of each step; run the steps whose outputs are missing (or all, with force).

    Returns a table of steps and their status."""
    rows = []
    for step in steps:
        done = step_done(step, settings)
        if force or (not done and run_missing):
            if step == "curves":
                todo = list(settings) if force else [s for s in settings if not step_done("curves", (s,))]
                run_step("curves", todo)
            else:
                run_step(step, settings)
            status = "ran now"
        else:
            status = "outputs present" if done else "MISSING: run `python -m paper_figures %s`" % step
        rows.append({"step": step, "status": status,
                     "example output": _rel(step_outputs(step, settings)[0])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- display
def _display_png_bytes(data, width):
    from IPython.display import Image, display
    display(Image(data=data, width=width))


def _png(im):
    """PNG bytes of a PIL image, reduced to a 256-colour palette (figures are flat colour; keeps notebooks small)."""
    buf = io.BytesIO()
    im.convert("RGB").quantize(colors=256, method=2, dither=0).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def show_png(path, width=900, max_px=1200):
    """Display a PNG downscaled to at most max_px wide and high, to keep notebooks small."""
    from PIL import Image as PILImage
    PILImage.MAX_IMAGE_PIXELS = None  # panels are exported at 500 dpi
    im = PILImage.open(path)
    im.thumbnail((max_px, max_px), PILImage.LANCZOS)
    if im.mode not in ("RGB", "L"):
        bg = PILImage.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A") if "A" in im.getbands() else None)
        im = bg
    _display_png_bytes(_png(im), min(width, im.size[0]))


def show_panel_png(data, width=700, max_px=1400):
    """Display PNG bytes (e.g. from ``capture_panels``) downscaled."""
    from PIL import Image as PILImage
    im = PILImage.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((max_px, max_px), PILImage.LANCZOS)
    _display_png_bytes(_png(im), min(width, im.size[0]))


def show_fig(fig, width=700, dpi=110):
    """Display a matplotlib figure as a PNG and close it."""
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    show_panel_png(buf.getvalue(), width=width)


def show_panel_grid(panels, keys, ncols=6, width=1000, max_px=1500):
    """Tile several small captured panels (same height) into one image, left to right."""
    from PIL import Image as PILImage
    ims = [PILImage.open(io.BytesIO(panels[k])).convert("RGB") for k in keys]
    rows = [ims[i:i + ncols] for i in range(0, len(ims), ncols)]
    W = max(sum(im.size[0] for im in r) for r in rows)
    H = sum(max(im.size[1] for im in r) for r in rows)
    canvas = PILImage.new("RGB", (W, H), "white")
    y = 0
    for r in rows:
        x = 0
        for im in r:
            canvas.paste(im, (x, y))
            x += im.size[0]
        y += max(im.size[1] for im in r)
    canvas.thumbnail((max_px, max_px), PILImage.LANCZOS)
    _display_png_bytes(_png(canvas), min(width, canvas.size[0]))


def show_svg(svg, width=800, max_px=1400):
    """Show the PNG written next to an SVG figure file."""
    show_png(Path(svg).with_suffix(".png"), width=width, max_px=max_px)


def written(paths):
    """Table of written figure files with their size."""
    return pd.DataFrame([{"format": k, "path": _rel(v),
                          "size (kB)": round(Path(v).stat().st_size / 1024)} for k, v in paths.items()])


# ----------------------------------------------------------------------------- panels drawn in a notebook
INLINE = {}  # tag -> PNG bytes of the panels drawn in the notebook


def _panel_png(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", transparent=False, bbox_inches=None)
    return buf.getvalue()


def show_panel(fig, tag, width=900, dpi=150):
    """Display a panel drawn in the notebook (kept as PNG bytes in ``INLINE``) and close the figure."""
    import matplotlib.pyplot as plt
    INLINE[tag] = _panel_png(fig)
    shown = _panel_png(fig, dpi=dpi)
    plt.close(fig)
    show_panel_png(shown, width=width, max_px=1500)


PANEL_DPI = 300  # PNG resolution of the panel files


def save_panel(fig, name, tag=None, width=900, show=True):
    """Write a panel to src/analysis/figures/<name>.svg, .pdf and .png (300 dpi; white background; the panel's exact
    size, no cropping), display it downscaled and close the figure. Returns the paths."""
    import matplotlib.pyplot as plt
    ensure(FIGURES)
    INLINE[tag or name] = _panel_png(fig)
    out = {"svg": FIGURES / f"{name}.svg", "pdf": FIGURES / f"{name}.pdf", "png": FIGURES / f"{name}.png"}
    fig.savefig(out["svg"], facecolor="white", transparent=False, bbox_inches=None)
    fig.savefig(out["pdf"], facecolor="white", transparent=False, bbox_inches=None)
    fig.savefig(out["png"], dpi=PANEL_DPI, facecolor="white", transparent=False, bbox_inches=None)
    plt.close(fig)
    if show:
        show_png(out["png"], width=width, max_px=1200)
    return out


def saved(paths):
    """One line per written file, relative to the repository."""
    root = FIGURES.parents[2]
    for p in (paths.values() if isinstance(paths, dict) else paths):
        p = Path(p)
        print(f"  {p.relative_to(root) if p.is_relative_to(root) else p}  ({p.stat().st_size / 1024:.0f} kB)")


def keep_panel(fig, tag):
    """Keep a PNG of a panel drawn in the notebook (as ``show_panel``) without displaying it; close the figure."""
    import matplotlib.pyplot as plt
    INLINE[tag] = _panel_png(fig)
    plt.close(fig)


def show_inline_grid(tags, ncols=6, width=1000):
    """Tile several panels kept by ``show_panel`` into one image."""
    show_panel_grid(INLINE, tags, ncols=ncols, width=width)


def same_values(mine, ref, what=""):
    """Check that a table computed in a notebook equals the one the pipeline wrote (numeric columns,
    aligned on index and columns; relative tolerance 1e-9) and say so."""
    a = pd.DataFrame(mine).select_dtypes("number")
    b = pd.DataFrame(ref).select_dtypes("number")
    b = b.reindex(index=a.index, columns=a.columns)
    ok = np.allclose(a.values.astype(float), b.values.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True)
    diff = np.nanmax(np.abs(a.values.astype(float) - b.values.astype(float))) if a.size else 0.0
    print(f"{what + ': ' if what else ''}{'same values as' if ok else 'DIFFERENT from'} the pipeline output "
          f"({a.shape[0]} rows x {a.shape[1]} columns, max |difference| = {diff:.1e})")
    if not ok:
        raise AssertionError(what or "values differ")


# ----------------------------------------------------------------------------- numbers cited in the text
def boot_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    return np.percentile(np.random.default_rng(seed).choice(v, (n, len(v))).mean(1), [2.5, 97.5])


def gain_summary(setting, metric="AUROC", diseases=None):
    """SELECTA vs uniform: per-disease gain = mean over cohort sizes of ((SELECTA / uniform) - 1) x 100
    on the raw fold-averaged curves (Tables S9-S17), summarized per model as mean ± SD across diseases."""
    df = pd.read_csv(STATISTICS / setting / f"_improvement_stats_{metric}.csv")
    df = df[df.method == "SELECTA"]
    if diseases is not None:
        df = df[df.Disease.isin(diseases)]
    g = df.groupby("ml_model").mean_improvement
    out = pd.DataFrame({"n diseases": g.size(), "mean gain (%)": g.mean(), "SD (%)": g.std(ddof=1)})
    out.index = out.index.map(MODEL_NAMES)
    out.index.name = f"{setting}, {metric.replace('normalized-', 'n')}"
    return out.loc[[m for m in ("EN", "MLP", "XGBoost") if m in out.index]].round(1)


def reduction_summary(setting, diseases=None):
    """Cohort-size reduction at equal AUROC vs uniform (Tables S10-S18): mean across diseases and 95%
    bootstrap CI over diseases (10,000 resamples, seed 0); flat-curve exclusions listed."""
    df = pd.read_csv(STATISTICS / setting / "_reduction_stats_AUROC.csv")
    excl = pd.read_csv(STATISTICS / setting / "_reduction_excluded_AUROC.csv")
    if diseases is not None:
        df = df[df.Disease.isin(diseases)]
    rows = []
    for m in ("en", "mlp", "xgboost"):
        d = df[df.ml_model == m].sort_values("Disease")
        if not len(d):
            continue
        lo, hi = boot_ci(d.mean_reduction.values)
        ex = excl[excl.ml_model == m].Disease.tolist()
        rows.append({"model": MODEL_NAMES[m], "n diseases": len(d), "mean reduction (%)": d.mean_reduction.mean(),
                     "95% CI low": lo, "95% CI high": hi, "excluded (flat curve)": ", ".join(ex) or "-"})
    return pd.DataFrame(rows).set_index("model").round(1)


def baseline_table(setting, baseline=None, metric=None):
    """Rows of data/intermediary_results/statistics/baseline_comparison_stats.csv (SELECTA − baseline normalized AULC)."""
    st = pd.read_csv(STATISTICS / "baseline_comparison_stats.csv")
    st = st[st.setting == setting]
    if baseline:
        st = st[st.baseline == baseline]
    if metric:
        st = st[st.metric == metric]
    return st.drop(columns="setting").reset_index(drop=True)


def reduction_vs_baselines(setting):
    r = pd.read_csv(STATISTICS / "reduction_vs_baselines_stats.csv")
    return r[r.setting == setting].drop(columns="setting").reset_index(drop=True)


def high_prevalence_multimodal():
    """The 13 high-prevalence multimodal diseases flagged in Supplementary Table S18."""
    flags = pd.read_excel(TABLES / "Supplementary_tables.xlsx", sheet_name="s18_prognosis_multimodal_reduct",
                          header=None).iloc[4:]
    flags[0] = flags[0].ffill()
    return sorted(set(flags[flags[6] == "yes"][0]))


def derived(name):
    return pd.read_csv(INTERMEDIARY / name)


def copy_pipeline_figure(src, name, exts=None):
    """Copy a figure file written by a pipeline step (data/intermediary_results/statistics/) to
    src/analysis/figures/<name>.<ext> under the paper's figure number. Returns the written paths."""
    src = Path(src)
    ensure(FIGURES)
    out = {}
    for ext in exts or [src.suffix.lstrip(".")]:
        s = src.with_suffix("." + ext)
        dst = FIGURES / f"{name}.{ext}"
        shutil.copy2(s, dst)
        out[ext] = dst
    return out
