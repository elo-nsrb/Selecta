"""Write the regenerated gains and reductions (data/intermediary_results/statistics/<setting>/) into a copy of the
Supplementary Tables workbook (Supplementary_tables_corrected.xlsx (manuscript folder)).

- Improvement sheets (S9, S11, S13, S15, S17): per (method, model, disease) mean and std for AUROC and
  normalized-AUPRC; an "Age/sex stratified" block (gain over uniform) is appended after the MEAN/MAX rows.
- Reduction sheets (S10, S12, S14, S16, S18): AUROC only; flat-curve exclusions written as "NA"
  (ignored by the AVERAGE/VAR/MAX formulas); bootstrap-over-diseases 95% CI of the mean reduction next
  to each MEAN row.
Updated cells are dark red. Formulas are kept and recalculate when Excel opens the file.

Usage: python -m paper_figures.supplementary_tables [template.xlsx] [out.xlsx]
(the sheets are then renumbered S1-S11 in the order of the results: `finalize`)
"""
import os
import sys
from copy import copy

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Font

from .paths import CROSS_TASK, STATISTICS, TABLE_TEMPLATE, TABLES, ensure
RED = "8B0000"
MODEL = {"en": "EN", "mlp": "MLP", "xgboost": "XGBoost"}
SHEETS = {
    "diagnosis": ("s9_diagnosis_improvements", "s10_diagnosis_reduction"),
    "prognosis_proteomics": ("s11_prognosis_prot_uni_improvem", "s12_prognosis_prot_uni_reductio"),
    "prognosis_metabolomics": ("s13_prognosis_metabo_improvemen", "s14_prognosis_metabo_reduction"),
    "stanford_neonatal": ("s15_metabolites_improvements", "s16_metabolites_reduction"),
    "multimodal": ("s17_prognosis_multimodal_improv", "s18_prognosis_multimodal_reduct"),
}


def red(cell, value):
    cell.value = value
    f = cell.font
    cell.font = Font(name=f.name, size=f.size, bold=f.bold, italic=f.italic, color=RED)


def boot_ci(values, n_boot=10000, seed=0):
    v = np.asarray(values, float)
    means = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    return np.percentile(means, [2.5, 97.5])


def fill_improvement(ws, setting):
    stats = {}
    for col, met in ((4, "AUROC"), (6, "normalized-AUPRC")):
        df = pd.read_csv(os.path.join(STATISTICS, setting, f"_improvement_stats_{met}.csv"))
        for r in df.itertuples():
            stats[(r.method, MODEL[r.ml_model], r.Disease, col)] = (r.mean_improvement, r.std_improvement)
    method = model = None
    unmatched = []
    for row in range(6, ws.max_row + 1):
        a, b, disease = (ws.cell(row, c).value for c in (1, 2, 3))
        method = a if a is not None else method
        model = b if b is not None else model
        if disease in (None, "-") or str(method).startswith(("MEAN", "MAX")):
            continue
        if not any((method, model, disease, col) in stats for col in (4, 6)):
            # disease not analysed in this setting (e.g. metabolomics conditions without detectable
            # signal): clear the stale template row instead of leaving old values
            for col in range(3, 8):
                ws.cell(row, col).value = None
            unmatched.append((row, method, model, disease))
            continue
        for col in (4, 6):
            key = (method, model, disease, col)
            if key in stats:
                mean, sd = stats[key]
                red(ws.cell(row, col), float(mean))
                red(ws.cell(row, col + 1), float(sd) if pd.notna(sd) else None)
            else:
                unmatched.append((row, method, model, disease))
    return sorted(set(unmatched))


def fill_reduction(ws, setting):
    df = pd.read_csv(os.path.join(STATISTICS, setting, "_reduction_stats_AUROC.csv"))
    stats = {(MODEL[r.ml_model], r.Disease): (r.mean_reduction, r.std_reduction) for r in df.itertuples()}
    excl = pd.read_csv(os.path.join(STATISTICS, setting, "_reduction_excluded_AUROC.csv"))
    excluded = {(MODEL[r.ml_model], r.Disease) for r in excl.itertuples()}

    # S18 carries prevalence flags in G/H; CI columns were appended after them.
    ci_col = next((c for c in range(1, ws.max_column + 1)
                   if str(ws.cell(4, c).value or "").startswith("95% CI")), None)
    if ci_col is None:
        # This template predates the bootstrap-CI columns (e.g. a from-scratch original):
        # add them now, after the S18 prevalence flags in G/H if present, else right after F.
        ci_col = 9 if str(ws.cell(3, 7).value or "").startswith("High prevalence") else 7
        ws.cell(4, ci_col).value = "95% CI of mean reduction (AUROC)"
    # AUPRC columns (E, F) and the AUPRC CI column are dropped: reduction is AUROC-only.
    for row in range(3, ws.max_row + 1):
        for col in (5, 6, ci_col + 1):
            if ws.cell(row, col).value is not None:
                red(ws.cell(row, col), None)

    disease, per_model, flags, unmatched = None, {}, {}, []
    for row in range(5, ws.max_row + 1):
        a, model = ws.cell(row, 1).value, ws.cell(row, 2).value
        disease = str(a) if a is not None else disease
        if model is None or disease.startswith(("MEAN", "MAX")):
            continue
        if ws.cell(row, 7).value == "yes":
            flags[disease] = True
        elif ws.cell(row, 8).value == "yes":
            flags[disease] = False
        if (model, disease) in excluded:
            red(ws.cell(row, 3), "NA")
            red(ws.cell(row, 4), "NA")
        elif (model, disease) in stats:
            mean, sd = stats[(model, disease)]
            red(ws.cell(row, 3), float(mean))
            red(ws.cell(row, 4), float(sd))
            per_model.setdefault(model, []).append((disease, float(mean)))
        else:
            unmatched.append((row, model, disease))

    for row in range(5, ws.max_row + 1):
        label = ws.cell(row, 1).value
        if label not in ("MEAN", "MEAN HIGH PREVALENCE", "MEAN LOW PREVALENCE"):
            continue
        for k in range(3):
            model = ws.cell(row + k, 2).value
            vals = [v for d, v in per_model.get(model, [])
                    if label == "MEAN" or flags.get(d) == (label == "MEAN HIGH PREVALENCE")]
            lo, hi = boot_ci(vals)
            red(ws.cell(row + k, ci_col), f"{lo:.1f} to {hi:.1f}")
    return unmatched


STRATIFIED_LABEL = "Age/sex stratified"


def stratified_gains(setting):
    """Gain of the age/sex-stratified design over uniform sampling, per (model, disease): mean and SD across cohort
    sizes of ((stratified / uniform) - 1) x 100 on the raw fold-averaged curves, at the cohort sizes the two grids
    share (the definition of the other rows of S9-S17). {(model, disease, col): (mean, sd)}; empty without runs."""
    from .baseline_comparison import _pipeline_curves
    out = {}
    for col, met in ((4, "AUROC"), (6, "normalized-AUPRC")):
        c = _pipeline_curves(setting, met)
        if "Stratified" not in set(c.method):
            return {}
        u = c[c.method == "Uniform"]
        s = c[c.method == "Stratified"].rename(columns={met: "s"})
        m = u.merge(s[["model", "disease", "n", "s"]], on=["model", "disease", "n"])
        g = ((m.s - m[met]) / m[met] * 100).groupby([m.model, m.disease]).agg(["mean", "std"])
        for (model, disease), r in g.iterrows():
            out[(model, disease, col)] = (r["mean"], r["std"])
    return out


def add_stratified_block(ws, setting):
    """Append an "Age/sex stratified" block (gain over uniform, same columns as the other methods) after the MEAN/MAX
    rows, with its own MEAN rows. Disease order follows the SELECTA block. Returns the unmatched (model, disease)."""
    stats = stratified_gains(setting)
    if not stats:
        return None
    rows, method, model = [], None, None
    for row in range(6, ws.max_row + 1):
        a, b, disease = (ws.cell(row, c).value for c in (1, 2, 3))
        method = a if a is not None else method
        model = b if b is not None else model
        if method == "SELECTA" and disease not in (None, "-"):
            rows.append((model, disease, row))
    style_row = rows[0][2]
    last = max(r for r in range(1, ws.max_row + 1) if any(ws.cell(r, c).value is not None for c in range(1, 8)))
    start = last + 2
    r, unmatched, model_rows = start, [], {}
    for model, disease, src in rows:
        for c in range(1, 8):
            ws.cell(r, c)._style = copy(ws.cell(src, c)._style)
        ws.cell(r, 3).value = disease
        for col in (4, 6):
            if (model, disease, col) in stats:
                mean, sd = stats[(model, disease, col)]
                red(ws.cell(r, col), float(mean))
                red(ws.cell(r, col + 1), float(sd) if pd.notna(sd) else None)
            else:
                unmatched.append((model, disease))
        model_rows.setdefault(model, []).append(r)
        r += 1
    red(ws.cell(start, 1), STRATIFIED_LABEL)
    ws.merge_cells(start_row=start, start_column=1, end_row=r - 1, end_column=1)
    for model, rr in model_rows.items():
        red(ws.cell(rr[0], 2), model)
        if len(rr) > 1:
            ws.merge_cells(start_row=rr[0], start_column=2, end_row=rr[-1], end_column=2)
    mean_row = r + 1
    for k, (model, rr) in enumerate(model_rows.items()):
        rng = lambda L: f"{L}{rr[0]}:{L}{rr[-1]}"
        vals = [f"MEAN ({STRATIFIED_LABEL.lower()})" if k == 0 else None, model, "-",
                f"=AVERAGE({rng('D')})", f"=SQRT(VAR({rng('D')}))", f"=AVERAGE({rng('F')})", f"=SQRT(VAR({rng('F')}))"]
        for c, v in enumerate(vals, 1):
            ws.cell(mean_row + k, c)._style = copy(ws.cell(style_row, c)._style)
            if v is not None:
                red(ws.cell(mean_row + k, c), v)
    return sorted(set(unmatched))


def run(src=TABLE_TEMPLATE, dst=None):
    dst = dst or TABLES / "Supplementary_tables.xlsx"
    ensure(os.path.dirname(dst))
    wb = openpyxl.load_workbook(src)
    for setting, (imp, redu) in SHEETS.items():
        if not os.path.exists(os.path.join(STATISTICS, setting, "_reduction_stats_AUROC.csv")):
            print(f"[{setting}] not regenerated yet, skipped")
            continue
        u1 = fill_improvement(wb[imp], setting)
        u2 = fill_reduction(wb[redu], setting)
        u3 = add_stratified_block(wb[imp], setting)
        print(f"[{setting}] age/sex-stratified block: {'no runs' if u3 is None else f'unmatched {u3}'}")
        print(f"[{setting}] unmatched improvement rows: {u1}")
        print(f"[{setting}] unmatched reduction rows: {u2}")
    wb.calculation.fullCalcOnLoad = True
    wb.save(dst)
    print("saved", dst)
    if os.path.exists(os.path.join(CROSS_TASK, "mixed_model_sensitivity.csv")):
        write_mixed_model_sheet(dst)
    finalize(dst)
    return dst


# ----------------------------------------------------------------------------- numbering in figure order, 30 diseases
# Supplementary Tables follow the order of the results (and of the Supplementary Figures): diagnosis, proteomic,
# metabolomic and neonatal prognosis, multimodal, then the mixed-model sensitivity analysis (S1-S11, previously
# S9-S18 and S21). The multimodal tables summarize all 30 diseases (no 13-disease high-prevalence summary).
RENUMBER = [  # (old sheet, new sheet, new number, setting label for the title)
    ("s9_diagnosis_improvements", "s1_diagnosis_improvements", 1, None),
    ("s10_diagnosis_reduction", "s2_diagnosis_reduction", 2, None),
    ("s11_prognosis_prot_uni_improvem", "s3_prognosis_prot_improvements", 3, None),
    ("s12_prognosis_prot_uni_reductio", "s4_prognosis_prot_reduction", 4, None),
    ("s13_prognosis_metabo_improvemen", "s5_prognosis_metabo_improvem", 5, None),
    ("s14_prognosis_metabo_reduction", "s6_prognosis_metabo_reduction", 6, "metabolomics"),
    ("s15_metabolites_improvements", "s7_neonatal_improvements", 7, None),
    ("s16_metabolites_reduction", "s8_neonatal_reduction", 8, None),
    ("s17_prognosis_multimodal_improv", "s9_multimodal_improvements", 9, None),
    ("s18_prognosis_multimodal_reduct", "s10_multimodal_reduction", 10, None),
    ("s21_mixed_model_sensitivity", "s11_mixed_model_sensitivity", 11, None),
]
STRATIFIED_LABEL = "Age/sex stratified (gain over uniform)"


def finalize(path):
    """Renumber the sheets and titles S1-S11 in the order of the results; correct the metabolomic reduction title;
    drop the high/low-prevalence (13/17-disease) summary rows and flags of the multimodal tables, so that every
    summary covers the 30 diseases; label the age/sex-stratified block as the gain of that design over uniform
    sampling (the opposite direction of the SELECTA rows' comparison is otherwise ambiguous). Changed cells: dark red."""
    import re
    wb = openpyxl.load_workbook(path)
    order = []
    for old, new, num, setting in RENUMBER:
        name = old if old in wb.sheetnames else new
        if name not in wb.sheetnames:
            continue
        ws = wb[name]
        ws.title = new
        t = str(ws["A1"].value or "")
        t2 = re.sub(r"^(Supplementary )?Table S\d+\.", f"Supplementary Table S{num}.", t)
        if setting == "metabolomics":
            t2 = t2.replace("(using proteomics)", "(using metabolomics)")
        if new.startswith(("s9_", "s10_")):
            t2 = t2.replace("on the 30 most common", "over the 30 most common")
        if t2 != t:
            red(ws["A1"], t2)
        order.append(ws)
        for row in ws.iter_rows():
            for c in row:
                v = c.value
                if not isinstance(v, str):
                    continue
                if v.upper().startswith(("MEAN HIGH PREVALENCE", "MEAN LOW PREVALENCE")):
                    for k in (0, 1, 2):                   # the summary row and its MLP and XGBoost rows
                        for cc in ws[c.row + k]:
                            if not isinstance(cc, openpyxl.cell.cell.MergedCell):
                                cc.value = None
                elif v in ("High prevalence", "Low prevalence"):
                    for r in range(c.row, ws.max_row + 1):
                        cc = ws.cell(r, c.column)
                        if not isinstance(cc, openpyxl.cell.cell.MergedCell):
                            cc.value = None
                elif v == "Age/sex stratified":
                    red(c, STRATIFIED_LABEL)
                elif v == "MEAN (age/sex stratified)":
                    red(c, "MEAN (age/sex stratified, gain over uniform)")
    wb._sheets = order + [w for w in wb._sheets if w not in order]
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)
    print("renumbered S1-S11 and cleaned", path)


# ----------------------------------------------------------------------------- Supplementary Table S21
TASK_NAMES = {"diagnosis": "Diagnosis (proteomics)", "prognosis_proteomics": "Prognosis (proteomics)",
              "prognosis_metabolomics": "Prognosis (metabolomics)", "stanford_neonatal": "Neonatal (Stanford metabolites)",
              "multimodal": "Multimodal (EHR + proteomics)"}
S21_TITLE = ("Supplementary Table S11. Sensitivity analysis: linear mixed model on fold-level % gains of SELECTA over each "
             "baseline (mean relative improvement across cohort sizes; five folds per disease, random intercept per disease, "
             "Wald test of the fixed intercept, BH-adjusted as the main test: SELECTA vs uniform across the three models, the six other baselines across themselves), next to the Wilcoxon "
             "signed-rank test on the per-disease % gains.")


def mixed_model_table():
    """Supplementary Table S21: mixed-model estimate and BH-adjusted P next to the disease-paired Wilcoxon BH P, for
    every task x model x metric x baseline (needs the `baselines` and `sensitivity` steps)."""
    m = pd.read_csv(os.path.join(CROSS_TASK, "mixed_model_sensitivity.csv"))
    w = pd.read_csv(os.path.join(STATISTICS, "baseline_comparison_stats.csv"))
    t = m.merge(w[["setting", "model", "metric", "baseline", "mean_diff", "p_adj"]],
                on=["setting", "model", "metric", "baseline"], suffixes=("_mixed", "_wilcoxon"))
    t["same_call"] = (t.p_adj_mixed < 0.05) == (t.p_adj_wilcoxon < 0.05)
    order = {k: i for i, k in enumerate(TASK_NAMES)}
    t = t.sort_values(["setting", "metric", "model", "baseline"], key=lambda c: c.map(order) if c.name == "setting" else c)
    return pd.DataFrame({
        "Task": t.setting.map(TASK_NAMES), "ML model": t.model,
        "Metric": t.metric.replace({"normalized-AUPRC": "Normalized AUPRC"}), "Baseline": t.baseline,
        "Diseases": t.n_conditions, "Fold-level observations": t.n_obs,
        "Mixed model: estimate (% gain)": t.estimate,
        "Mixed model: P (BH)": t.p_adj_mixed,
        "Wilcoxon: mean % gain over diseases": t.mean_diff,
        "Wilcoxon: P (BH)": t.p_adj_wilcoxon,
        "Same significance call (P < 0.05)": t.same_call.map({True: "yes", False: "no"}),
    }).reset_index(drop=True)


def write_mixed_model_sheet(path, sheet="s21_mixed_model_sensitivity"):
    """Add (or replace) Supplementary Table S21 in the workbook at `path`, in the layout of S9-S18."""
    t = mixed_model_table()
    wb = openpyxl.load_workbook(path)
    if sheet in wb.sheetnames:
        del wb[sheet]
    ws = wb.create_sheet(sheet)
    ws["A1"] = S21_TITLE
    ws["A1"].font = Font(name="Arial", size=12, bold=True)
    for j, col in enumerate(t.columns, 1):
        c = ws.cell(row=3, column=j, value=col)
        c.font = Font(name="Arial", size=10, bold=True)
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = 24 if j <= 4 else 18
    for i, row in enumerate(t.itertuples(index=False), 4):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=v.item() if hasattr(v, "item") else v)
            c.font = Font(name="Arial", size=10)
    wb.save(path)
    print(f"saved {sheet} ({len(t)} rows) in", path)
    return t


if __name__ == "__main__":
    run(*sys.argv[1:3])
