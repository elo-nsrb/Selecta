"""Combine the panels written by generate_all_panels.py into one working/review composite per
main-text figure number. This is an auto-laid-out stack/grid for reviewing panel content and
statistics together -- it is NOT a reconstruction of the final published manuscript figure (that
used Inkscape templates and Illustrator artwork -- schematics, exact spacing, legends -- that are
not in this repo, plus a build_figure() helper that no longer exists anywhere including git history).

Usage: python -m paper_figures.combine_panels
"""
import os

from PIL import Image, ImageDraw, ImageFont

from .paths import FIGURES

PAD = 16
LABEL_H = 28


def _font():
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, 16)
    return ImageFont.load_default()


FONT = _font()


def _load(name):
    path = os.path.join(FIGURES, f"{name}.png")
    if not os.path.exists(path):
        return None
    return Image.open(path).convert("RGB")


def stack_vertical(names, out_name, title):
    imgs = [(n, _load(n)) for n in names]
    imgs = [(n, im) for n, im in imgs if im is not None]
    if not imgs:
        print(f"  {out_name}: nothing to combine (no panels found), skipped")
        return
    width = max(im.width for _, im in imgs) + 2 * PAD
    height = PAD + sum(im.height + LABEL_H + PAD for _, im in imgs)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = PAD
    for name, im in imgs:
        draw.text((PAD, y), name, fill="black", font=FONT)
        y += LABEL_H
        canvas.paste(im, (PAD, y))
        y += im.height + PAD
    out_path = os.path.join(FIGURES, out_name)
    canvas.save(out_path)
    print(f"  wrote {out_name} ({len(imgs)}/{len(names)} panels: "
          f"{', '.join(n for n, _ in imgs)})")
    missing = [n for n, im in zip(names, (_load(n) for n in names)) if im is None]
    if missing:
        print(f"    missing (not generated): {', '.join(missing)}")


def grid(names_grid, out_name):
    """names_grid: list of rows, each a list of panel names (None for an empty cell)."""
    rows = []
    for row in names_grid:
        imgs = [(n, _load(n)) if n else (n, None) for n in row]
        rows.append(imgs)
    row_heights = [max((im.height for _, im in r if im is not None), default=0) + LABEL_H for r in rows]
    col_widths_per_row = [[im.width if im is not None else 0 for _, im in r] for r in rows]
    width = max((sum(w) + PAD * (len(w) + 1) for w in col_widths_per_row), default=0)
    height = PAD + sum(h + PAD for h in row_heights)
    if width == 0 or height == PAD:
        print(f"  {out_name}: nothing to combine, skipped")
        return
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = PAD
    found, total = 0, 0
    for row, rh in zip(rows, row_heights):
        x = PAD
        for name, im in row:
            total += 1 if name else 0
            if im is not None:
                draw.text((x, y), name, fill="black", font=FONT)
                canvas.paste(im, (x, y + LABEL_H))
                x += im.width + PAD
                found += 1
            elif name:
                draw.text((x, y), f"{name} (missing)", fill="red", font=FONT)
                x += 200 + PAD
        y += rh + PAD
    out_path = os.path.join(FIGURES, out_name)
    canvas.save(out_path)
    print(f"  wrote {out_name} ({found}/{total} panels present)")


def main():
    print("Combining panels (auto layout, not the published manuscript layout) ->", FIGURES)

    # Figure 3: B, C, D share near-identical width and were designed to stack as one column.
    stack_vertical(["Fig3B_prognosis_proteomics", "Fig3C_prognosis_metabolomics", "Fig3D_neonatal"],
                   "Figure3_combined.png", "Figure 3")

    # Figure 2: whatever subset of panels exist right now (B/D/F were skipped -- see
    # generate_all_panels.py's skip log for why).
    grid([["Fig2B_learning_curves_MLP_AUROC", "Fig2C_coverage_diagnosis"],
          ["Fig2D_SELECTA_vs_every_baseline", "Fig2G_ablation_diagnosis"],
          ["Fig2E_diagnosis"], ["Fig2E_prognosis_proteomics"], ["Fig2E_prognosis_metabolomics"],
          ["Fig2E_stanford_neonatal"], ["Fig2E_multimodal"], ["Fig2F_performance_in_women"]],
         "Figure2_combined.png")

    # Figure 4: B/BCD (multimodal baseline) plus C-H (interpretability, one column per model).
    grid([["Fig4B_top_multimodal"], ["Fig4BCD_multimodal"],
          ["Fig4C_nonzero_features_EN", "Fig4C_nonzero_features_XGBoost"],
          ["Fig4D_gini_EN", "Fig4D_gini_XGBoost"],
          ["Fig4E_coefficient_of_variation_EN", "Fig4E_coefficient_of_variation_XGBoost"],
          ["Fig4F_explained_prediction_EN", "Fig4F_explained_prediction_XGBoost"],
          ["Fig4G_rank_correlation_EN", "Fig4G_rank_correlation_XGBoost"],
          ["Fig4H_jaccard_EN", "Fig4H_jaccard_XGBoost"],
          ["Fig4_design_legend"]],
         "Figure4_combined.png")

    # Figure 6
    stack_vertical(["Fig6B_real_time_enrollment"], "Figure6_combined.png", "Figure 6")

    # Supplementary: whatever supp_* outputs exist.
    stack_vertical(["Supplementary_Figure_cohort_reduction_all_tasks",
                    "Supplementary_Figure_multimodal_per_disease"] +
                   [f"Supplementary_task_summary_{s}" for s in
                    ("diagnosis", "prognosis_proteomics", "prognosis_metabolomics",
                     "stanford_neonatal", "multimodal")],
                   "Supplementary_combined.png", "Supplementary")


if __name__ == "__main__":
    main()
