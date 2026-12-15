"""Baseline characteristics of Effective vs Ineffective groups (manuscript Table-2).

Continuous variables: Shapiro-Wilk in each group -> independent t-test if both
groups are normal, otherwise Mann-Whitney U. Categorical variables: Chi-square
test (Fisher's exact for 2x2 tables with an expected count < 5).
"""
import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


def _fmt(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def _p_fmt(p):
    if pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _continuous_row(col, g1, g0):
    g1, g0 = g1.dropna(), g0.dropna()
    sw1 = stats.shapiro(g1).pvalue if len(g1) >= 3 else np.nan
    sw0 = stats.shapiro(g0).pvalue if len(g0) >= 3 else np.nan
    normal = (sw1 > cfg.BASELINE_NORMALITY_ALPHA) and (sw0 > cfg.BASELINE_NORMALITY_ALPHA)
    if normal:
        test = "t-test" if cfg.BASELINE_TTEST_EQUAL_VAR else "Welch t-test"
        p = stats.ttest_ind(g1, g0, equal_var=cfg.BASELINE_TTEST_EQUAL_VAR).pvalue
    else:
        test = "Mann-Whitney U"
        p = stats.mannwhitneyu(g1, g0, alternative="two-sided").pvalue
    q1 = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]"
    return {
        "variable": cfg.FEATURES[col]["label"], "column": col, "level": "",
        "effective_mean_sd": f"{_fmt(g1.mean())} ({_fmt(g1.std())})",
        "ineffective_mean_sd": f"{_fmt(g0.mean())} ({_fmt(g0.std())})",
        "effective_median_iqr": q1(g1), "ineffective_median_iqr": q1(g0),
        "n_effective": len(g1), "n_ineffective": len(g0),
        "shapiro_p_effective": sw1, "shapiro_p_ineffective": sw0,
        "test": test, "p_value": p,
    }


def _categorical_rows(col, df):
    sub = df[[col, cfg.TARGET]].dropna()
    table = pd.crosstab(sub[col], sub[cfg.TARGET])
    for c in (0, 1):
        if c not in table.columns:
            table[c] = 0
    table = table[[1, 0]]
    if table.shape[0] < 2:
        p, test = np.nan, "n/a"
    else:
        chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
        test = "Chi-square"
        if table.shape == (2, 2) and (expected < 5).any():
            p = stats.fisher_exact(table.to_numpy()).pvalue
            test = "Fisher exact"
    n1, n0 = table[1].sum(), table[0].sum()
    levels = table.index.tolist()
    if len(levels) == 2 and set(levels) == {0, 1}:
        levels = [1]                      # binary -> report the "yes"/1 level only
    rows = []
    for i, lev in enumerate(levels):
        rows.append({
            "variable": cfg.FEATURES[col]["label"], "column": col, "level": f"{lev:g}",
            "effective_mean_sd": f"{table.loc[lev, 1]} ({100 * table.loc[lev, 1] / n1:.1f}%)",
            "ineffective_mean_sd": f"{table.loc[lev, 0]} ({100 * table.loc[lev, 0] / n0:.1f}%)",
            "effective_median_iqr": "", "ineffective_median_iqr": "",
            "n_effective": n1, "n_ineffective": n0,
            "shapiro_p_effective": np.nan, "shapiro_p_ineffective": np.nan,
            "test": test if i == 0 else "", "p_value": p if i == 0 else np.nan,
        })
    return rows


def baseline_table(df, columns):
    """df must contain the outcome column. Returns a tidy DataFrame."""
    rows = []
    for col in columns:
        kind = cfg.FEATURES[col]["kind"]
        if kind == "numeric" or col in cfg.BASELINE_AS_CONTINUOUS:
            rows.append(_continuous_row(col, df.loc[df[cfg.TARGET] == 1, col],
                                        df.loc[df[cfg.TARGET] == 0, col]))
        else:
            rows.extend(_categorical_rows(col, df))
    out = pd.DataFrame(rows)
    out["p_formatted"] = out["p_value"].map(_p_fmt)
    out["significant"] = out["p_value"] < cfg.BASELINE_ALPHA
    n1 = int((df[cfg.TARGET] == 1).sum())
    n0 = int((df[cfg.TARGET] == 0).sum())
    out = out.rename(columns={
        "effective_mean_sd": f"Effective (n={n1}) mean (SD) / n (%)",
        "ineffective_mean_sd": f"Ineffective (n={n0}) mean (SD) / n (%)",
    })
    return out
