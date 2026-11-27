"""Multiple-testing correction used throughout the paper: Benjamini-Hochberg (false discovery rate).

Benchmark families (SELECTA vs each baseline, gains and cohort-size reductions): BH across the seven baselines within
each task, model and metric. Every other family (ablation arms, case/control designs, input representations, coverage
metrics, women subgroup, full-cohort ceiling, correlations, interpretability, real-time enrollment, biological
validation, mixed-model sensitivity) is BH-adjusted across the tests of that family. Equivalence tests are not adjusted.

The adjusted P values are stored in the column ``p_adj``.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

METHOD = "fdr_bh"


def p_adjust(p):
    """BH-adjusted P values; NaN entries are left out of the family and stay NaN."""
    p = pd.Series(np.asarray(p, dtype=float))
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok], method=METHOD)[1]
    return out.values


def adjust_within(df, by, p="p_raw", out="p_adj"):
    """BH within each group of ``by`` (list of columns; [] = one family)."""
    df = df.copy()
    df[out] = np.nan
    groups = df.groupby(by).groups.items() if by else [(None, df.index)]
    for _, idx in groups:
        df.loc[idx, out] = p_adjust(df.loc[idx, p])
    return df


def adjust_benchmark(df, family, model="model", baseline="baseline", p="p_raw", out="p_adj"):
    """Benchmark: BH across the baselines within ``family`` (task and metric columns) and model."""
    return adjust_within(df, family + [model], p, out)
