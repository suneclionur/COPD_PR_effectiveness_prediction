"""Data loading, plausibility checks and the train/test split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as cfg


def feature_columns():
    """Model predictors (FEATURES entries with use=True), in config order."""
    return [c for c, spec in cfg.FEATURES.items() if spec["use"]]


def numeric_columns():
    return [c for c in feature_columns() if cfg.FEATURES[c]["kind"] == "numeric"]


def categorical_columns():
    return [c for c in feature_columns() if cfg.FEATURES[c]["kind"] == "categorical"]


def label(col):
    """Display name of a raw column."""
    return cfg.FEATURES.get(col, {}).get("label", col)


def load_raw():
    df = pd.read_csv(cfg.DATA_FILE)
    missing = [c for c in list(cfg.FEATURES) + [cfg.TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns defined in config.FEATURES but not found in the CSV: {missing}")
    return df


def clean(df):
    """Apply plausibility limits and basic hygiene. Returns (clean_df, quality_report).

    Nothing here is *learned* from the data (limits are fixed a priori), so it is
    safe to run before the train/test split. Imputation/scaling happen later,
    inside the model pipelines, fitted on training data only.
    """
    df = df.copy()
    n_raw = len(df)

    if df[cfg.TARGET].isna().any():
        df = df[df[cfg.TARGET].notna()]
    df[cfg.TARGET] = df[cfg.TARGET].astype(int)

    n_dup = int(df.duplicated().sum())
    if cfg.DROP_DUPLICATE_ROWS and n_dup:
        df = df.drop_duplicates()

    rows = []
    for col, spec in cfg.FEATURES.items():
        lo, hi = spec["range"]
        s = pd.to_numeric(df[col], errors="coerce")
        n_missing = int(s.isna().sum())
        below = s < lo
        above = s > hi
        n_out = int(below.sum() + above.sum())
        out_values = sorted(s[below | above].dropna().unique().tolist())
        if cfg.OUT_OF_RANGE_ACTION == "nan":
            s = s.mask(below | above)
        elif cfg.OUT_OF_RANGE_ACTION == "clip":
            s = s.clip(lo, hi)
        df[col] = s
        rows.append({
            "column": col,
            "label": spec["label"],
            "kind": spec["kind"],
            "used_in_model": spec["use"],
            "range_min": lo,
            "range_max": hi,
            "n": len(s),
            "n_missing_raw": n_missing,
            "pct_missing_raw": round(100 * n_missing / len(s), 1),
            "n_out_of_range": n_out,
            "out_of_range_values": ", ".join(f"{v:g}" for v in out_values),
            "action": cfg.OUT_OF_RANGE_ACTION if n_out else "",
            "n_missing_after_cleaning": int(df[col].isna().sum()),
            "min": s.min(), "max": s.max(),
        })
    report = pd.DataFrame(rows)
    summary = {
        "n_rows_raw": n_raw,
        "n_duplicate_rows": n_dup,
        "n_rows_clean": len(df),
        "n_effective": int((df[cfg.TARGET] == 1).sum()),
        "n_ineffective": int((df[cfg.TARGET] == 0).sum()),
    }
    return df.reset_index(drop=True), report, summary


def split(df, seed=None):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test.

    seed=None -> cfg.RANDOM_STATE (used by main.py); seed_search.py passes its own seed.
    """
    X = df[feature_columns()]
    y = df[cfg.TARGET].to_numpy()
    return train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, shuffle=True,
        random_state=cfg.RANDOM_STATE if seed is None else seed,
    )
