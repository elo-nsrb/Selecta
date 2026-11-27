"""Generate every currently-derivable manuscript panel into one flat folder (FIGURES), using today's
corrected plot_mean_performance (mean-of-per-point-ratios, EWMA smoothed) and freshly regenerated
data/intermediary_results/statistics/. This does not reconstruct the manuscript's exact published pixel
layout (that needed Inkscape/Illustrator template files that are not in this repo, and a build_figure()
helper that no longer exists anywhere, including git history) -- every panel below is rendered as its own
standalone image, sized to its own content, not placed into a shared manuscript canvas.

Usage: python -m paper_figures.generate_all_panels
"""
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import FIGURES, SETTINGS, ensure

SKIPPED = []  # (name, reason)
OK = []


def save(fig, name):
    ensure(FIGURES)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches=None)
    plt.close(fig)
    OK.append(name)
    print(f"  wrote {name}")


def skip(name, reason):
    SKIPPED.append((name, reason))
    print(f"  SKIPPED {name}: {reason}")


def try_call(name, fn):
    try:
        return fn()
    except Exception as e:
        skip(name, f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return None


def main():
    from . import panels as p

    # ---- group 1: already self-saving (call once, nothing else to do) ----
    try_call("Supplementary_Figure_cohort_reduction_all_tasks", p.supp_reduction_all_tasks)
    for setting in SETTINGS:
        try_call(f"Supplementary_task_summary_{setting}", lambda s=setting: p.supp_task_summary(s))
    # supp_multimodal_per_disease() needs Supplementary_tables.xlsx (the `tables` pipeline step),
    # which itself needs src/analysis/templates/Supplementary_tables_template.xlsx -- that template
    # file is not in this repo (pre-existing gap, not introduced here).
    try_call("Supplementary_Figure_multimodal_per_disease", p.supp_multimodal_per_disease)

    # ---- group 2: self-contained, return fig(s) without saving ----
    def do_fig3():
        figs = p.fig3_rows()
        names = {"fig3B": "Fig3B_prognosis_proteomics", "fig3C": "Fig3C_prognosis_metabolomics",
                 "fig3D": "Fig3D_neonatal"}
        for tag, fig in figs.items():
            save(fig, names[tag])
    try_call("Fig3_rows", do_fig3)

    def do_fig6b():
        save(p.fig6b_panel(), "Fig6B_real_time_enrollment")
    try_call("Fig6B", do_fig6b)

    # ---- group 3: need an external box (manuscript-exact layout is gone; auto-size instead) ----
    def do_e_panel(setting):
        xs = [(665, 890), (940, 1165), (1215, 1440)]
        y0, y1 = 20, 20 + 28 * 18  # generous height for up to ~18 diseases
        box = (0, 0, 1500, y1 + 120)
        rects = [(xs[i][0], y0, xs[i][1], y1) for i in range(3)]
        fig = p.e_panel(setting, box, rects, label_fs=14, tick_fs=13, cap_fs=14, ms=8)
        save(fig, f"Fig2E_{setting}")
    for setting in SETTINGS:
        try_call(f"Fig2E_{setting}", lambda s=setting: do_e_panel(s))

    def do_fig4_bcd():
        box = (0, 0, 1700, 950)
        fig = p.fig4_bcd(box, label_fs=14, tick_fs=13, ms=8, cap_fs=14, letter_fs=20, bold=set())
        save(fig, "Fig4BCD_multimodal")
    try_call("Fig4BCD_multimodal", do_fig4_bcd)

    def do_fig4_b_top():
        box = (0, 0, 1700, 400)
        fig = p.fig4_b_top(box, label_fs=14, tick_fs=13, ms=8, cap_fs=14, letter_fs=20)
        save(fig, "Fig4B_top_multimodal")
    try_call("Fig4B_top_multimodal", do_fig4_b_top)

    def do_g_panel():
        box = (0, 0, 1500, 300)
        fig = p.g_panel(box, label_fs=11, tick_fs=10, title_fs=12, letter_fs=18)
        save(fig, "Fig2G_ablation_diagnosis")
    try_call("Fig2G_ablation_diagnosis", do_g_panel)

    def do_coverage_panel():
        box = (0, 0, 500, 450)
        rect = (40, 20, 460, 420)
        fig = p.new_figure(box)
        ax = p.px_axes(fig, box, rect)
        # coverage_panel builds its own fig internally, so call it directly instead
        fig2, pval = p.coverage_panel(box, rect, tick_fs=10, title_fs=11, legend_fs=9, p_fs=9)
        plt.close(fig)
        save(fig2, "Fig2C_coverage_diagnosis")
    try_call("Fig2C_coverage_diagnosis", do_coverage_panel)

    def do_female_subgroup():
        box = (0, 0, 650, 700)
        rects = [(90, 40, 630, 340), (90, 380, 630, 680)]
        fig = p.female_subgroup_panel(box, rects, tick_fs=12, label_fs=13, title_fs=14, letter="F")
        save(fig, "Fig2F_performance_in_women")
    try_call("Fig2F_performance_in_women", do_female_subgroup)

    # Interpretability (Fig4 C-H): needs data/intermediary_results/interpretability_metrics_en.csv and
    # interpretability_pvalues_adj.csv -- both missing (EN SHAP + BH p-values not computed for this
    # pipeline yet; a separate, already-known PII-access-restricted step the user runs herself).
    import os as _os
    from .paths import INTERMEDIARY
    missing = [f for f in ("interpretability_metrics_en.csv", "interpretability_pvalues_adj.csv")
               if not _os.path.exists(_os.path.join(str(INTERMEDIARY), f))]
    if missing:
        skip("Fig4CH_interpretability", f"missing input(s): {', '.join(missing)} "
             "(EN SHAP / BH p-values not yet computed -- blocked upstream, needs user to run "
             "notebook 11's EN section + notebook 12's final pass herself, per the PII-access restriction)")
    else:
        for model in ("en", "xgboost"):
            for metric, label, kind in (("AUROC", "AUROC", "curve"), ("AUPRC", "AUPRC", "curve")):
                def do_interp(m=model, met=metric, lab=label, k=kind):
                    box = (0, 0, 500, 400)
                    rect = (60, 20, 460, 380)
                    fig = p.interpretability_panel(m, met, lab, k, box, rect, tick_fs=10, label_fs=11, p_fs=10)
                    save(fig, f"Fig4CH_interpretability_{m}_{met}_{k}")
                try_call(f"Fig4CH_interpretability_{model}_{metric}_{kind}", do_interp)

    # forest_row / learning_curves / reduction_diagnostic: need a specific setting/model/disease choice
    # that is not evident from any comment or config in the repo (which exact disease the manuscript's
    # Fig2F-style single-disease diagnostic illustrates, and which rect grid Fig2B's per-disease learning
    # curves actually used) -- skipping rather than guessing, per the user's own instruction not to
    # fabricate scientific content.
    skip("Fig2B_learning_curves", "needs a disease->rect grid assignment not evident from any config/comment "
         "in the repo -- not guessed; e_panel/fig3_rows already cover the gain numbers from the same data")
    skip("Fig2F_reduction_diagnostic_example", "needs a specific (setting, disease, model) choice for the "
         "single-disease cohort-size-reduction illustration, not evident from any config/comment in the repo")

    print(f"\n{len(OK)} panels written to {FIGURES}")
    print(f"{len(SKIPPED)} skipped:")
    for name, reason in SKIPPED:
        print(f"  - {name}: {reason}")


if __name__ == "__main__":
    main()
