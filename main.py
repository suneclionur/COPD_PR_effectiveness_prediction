"""
Train, tune and evaluate all models of the study, save every result table,
the fitted models and all figures.

    python main.py

Outputs (see README.md):  results/tables, results/figures, results/models,
results/artifacts, results/run_info.json, results/run_log.txt
"""
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore")   # also silences parallel workers

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve

import config as cfg
from copdpr import data as D
from copdpr.baseline_stats import baseline_table
from copdpr.metrics import bootstrap_ci, compute_metrics
from copdpr.models import build_pipeline, enabled_models, model_name, param_grid
from copdpr.plotting import make_all_figures

warnings.filterwarnings("ignore")
CSV_KW = dict(encoding="utf-8-sig")
_LOG_LINES = []


def log(msg=""):
    line = f"[{datetime.now():%H:%M:%S}] {msg}" if msg else ""
    _LOG_LINES.append(line)
    if cfg.VERBOSE:
        print(line, flush=True)


def make_dirs():
    for d in (cfg.OUTPUT_DIR, cfg.TABLES_DIR, cfg.FIGURES_DIR, cfg.MODELS_DIR, cfg.ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def cv_splitter():
    return StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)


def fmt_ci(v, lo, hi, d=cfg.DECIMALS):
    return f"{v:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"


def train_one(key, X_train, X_test, y_train, y_test):
    m = cfg.MODELS[key]
    t0 = time.time()
    gs = GridSearchCV(build_pipeline(key), param_grid(key), scoring=cfg.CV_SCORING, cv=cv_splitter(),
                      n_jobs=m["n_jobs"], refit=True, error_score="raise")
    gs.fit(X_train, y_train)
    fit_time = time.time() - t0
    best = gs.best_estimator_

    cvr = pd.DataFrame(gs.cv_results_)
    cvr.to_csv(cfg.ARTIFACTS_DIR / f"cv_results_{key}.csv", index=False, **CSV_KW)
    bi = gs.best_index_
    fold_scores = [cvr.loc[bi, f"split{i}_test_score"] for i in range(cfg.CV_FOLDS)]

    p_test = best.predict_proba(X_test)[:, 1]
    p_train = best.predict_proba(X_train)[:, 1]
    met_test = compute_metrics(y_test, p_test)
    ci = bootstrap_ci(y_test, p_test)
    met_train = compute_metrics(y_train, p_train)

    joblib.dump(best, cfg.MODELS_DIR / f"{key}.joblib")

    # Permutation importance on raw (pre-pipeline) features
    Xp, yp = (X_test, y_test) if cfg.PERM_ON == "test" else (X_train, y_train)
    pi = permutation_importance(best, Xp, yp, scoring=cfg.PERM_SCORING, n_repeats=cfg.PERM_N_REPEATS,
                                random_state=cfg.RANDOM_STATE, n_jobs=m["n_jobs"])
    imp = pd.DataFrame({"feature": Xp.columns, "label": [D.label(c) for c in Xp.columns],
                        "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
    reps = pd.DataFrame(pi.importances, columns=[f"rep_{i}" for i in range(cfg.PERM_N_REPEATS)])
    imp = pd.concat([imp, reps], axis=1).sort_values("importance_mean", ascending=False)
    imp.to_csv(cfg.ARTIFACTS_DIR / f"permutation_{key}.csv", index=False, **CSV_KW)

    if cfg.RUN_LEARNING_CURVES:
        sizes, tr, va = learning_curve(best, X_train, y_train, cv=cv_splitter(), scoring=cfg.CV_SCORING,
                                       train_sizes=np.array(cfg.LEARNING_CURVE_SIZES),
                                       n_jobs=m["n_jobs"], shuffle=True, random_state=cfg.RANDOM_STATE)
        pd.DataFrame({"train_size": sizes, "train_mean": tr.mean(1), "train_std": tr.std(1),
                      "val_mean": va.mean(1), "val_std": va.std(1)}).to_csv(
            cfg.ARTIFACTS_DIR / f"learning_curve_{key}.csv", index=False, **CSV_KW)

    clf = best.named_steps["clf"]
    if key == "nn" and hasattr(clf, "history_"):
        pd.DataFrame(clf.history_).to_csv(cfg.ARTIFACTS_DIR / "nn_history.csv", index=False, **CSV_KW)
    elif key == "nn" and hasattr(clf, "loss_curve_"):
        pd.DataFrame({"loss": clf.loss_curve_}).to_csv(cfg.ARTIFACTS_DIR / "nn_history.csv", index=False)

    best_params = {k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v)
                   for k, v in gs.best_params_.items()}
    log(f"    best params: {best_params}")
    log(f"    CV {cfg.CV_SCORING}: {np.mean(fold_scores):.3f} +/- {np.std(fold_scores):.3f} | "
        f"test AUC {met_test['roc_auc']:.3f} | acc {met_test['accuracy']:.3f} | "
        f"sens {met_test['sensitivity']:.3f} | spec {met_test['specificity']:.3f} | {fit_time:.0f}s")
    return dict(key=key, p_test=p_test, met_test=met_test, ci=ci, met_train=met_train,
                fold_scores=fold_scores, best_params=best_params, fit_time=fit_time,
                n_candidates=len(cvr))


def main():
    t_start = time.time()
    make_dirs()
    log("COPD PR-effectiveness ML pipeline")
    log(f"Data: {cfg.DATA_FILE}")

    # ---------------------------------------------------------------- data
    raw = D.load_raw()
    df, quality, summary = D.clean(raw)
    quality.to_csv(cfg.TABLES_DIR / "data_quality.csv", index=False, **CSV_KW)
    log(f"Rows: {summary['n_rows_clean']} (raw {summary['n_rows_raw']}, duplicates {summary['n_duplicate_rows']}) "
        f"| Effective {summary['n_effective']} / Ineffective {summary['n_ineffective']}")
    oor = quality[quality["n_out_of_range"] > 0]
    for _, r in oor.iterrows():
        log(f"  out-of-range -> {cfg.OUT_OF_RANGE_ACTION}: {r['column']} ({r['n_out_of_range']}): "
            f"{r['out_of_range_values']}")
    feats = D.feature_columns()
    log(f"Predictors ({len(feats)}): {len(D.numeric_columns())} numeric, "
        f"{len(D.categorical_columns())} categorical {D.categorical_columns()}")

    # ---------------------------------------------------------------- Table 2
    base_cols = list(cfg.FEATURES) if cfg.BASELINE_INCLUDE_UNUSED else feats
    baseline = baseline_table(df, base_cols)
    baseline.to_csv(cfg.TABLES_DIR / "baseline_characteristics.csv", index=False, **CSV_KW)
    sig = baseline.loc[baseline["significant"], "variable"].tolist()
    log(f"Baseline table saved. Significant (p<{cfg.BASELINE_ALPHA}): {sig}")

    # ---------------------------------------------------------------- split
    X_train, X_test, y_train, y_test = D.split(df)

    pd.DataFrame({"row": np.r_[X_train.index, X_test.index],
                  "set": ["train"] * len(X_train) + ["test"] * len(X_test),
                  cfg.TARGET: np.r_[y_train, y_test]}).sort_values("row").to_csv(
        cfg.ARTIFACTS_DIR / "train_test_split.csv", index=False, **CSV_KW)
    log(f"Split: train {len(y_train)} ({y_train.sum()} effective) | test {len(y_test)} "
        f"({y_test.sum()} effective)")

    # ---------------------------------------------------------------- models
    results = []
    for key in enabled_models():
        log(f"  [{key}] {model_name(key)} - grid search ({cfg.CV_FOLDS}-fold CV, {cfg.CV_SCORING})")
        results.append(train_one(key, X_train, X_test, y_train, y_test))

    # ---------------------------------------------------------------- tables
    pred = pd.DataFrame({"row": X_test.index, "y_true": y_test})
    for r in results:
        pred[f"prob_{r['key']}"] = r["p_test"]
        pred[f"pred_{r['key']}"] = (r["p_test"] >= cfg.DECISION_THRESHOLD).astype(int)
    pred.to_csv(cfg.ARTIFACTS_DIR / "predictions_test.csv", index=False, **CSV_KW)

    rows, rows_fmt, rows_train, rows_cv, rows_cm = [], [], [], [], []
    for r in results:
        k, mt, ci = r["key"], r["met_test"], r["ci"]
        row = {"model": k, "name": model_name(k)}
        row.update({m: mt[m] for m in cfg.METRICS})
        row.update({f"{m}_lo": ci[m][0] for m in cfg.METRICS})
        row.update({f"{m}_hi": ci[m][1] for m in cfg.METRICS})
        row.update({c: mt[c] for c in ("tp", "fn", "fp", "tn")})
        rows.append(row)
        rows_fmt.append({"Model": model_name(k),
                         **{cfg.METRICS[m]: fmt_ci(mt[m], *ci[m]) for m in cfg.METRICS}})
        rows_train.append({"Model": model_name(k),
                           **{cfg.METRICS[m]: round(r["met_train"][m], cfg.DECIMALS) for m in cfg.METRICS}})
        rows_cv.append({"Model": model_name(k),
                        f"CV {cfg.CV_SCORING} mean": round(np.mean(r["fold_scores"]), cfg.DECIMALS),
                        f"CV {cfg.CV_SCORING} SD": round(np.std(r["fold_scores"]), cfg.DECIMALS),
                        f"Train {cfg.CV_SCORING} (apparent)": round(r["met_train"][cfg.CV_SCORING], cfg.DECIMALS),
                        f"Test {cfg.CV_SCORING}": round(mt[cfg.CV_SCORING], cfg.DECIMALS),
                        "Candidates searched": r["n_candidates"],
                        "Search time (s)": round(r["fit_time"], 1),
                        "Best hyper-parameters": json.dumps(r["best_params"])})
        rows_cm.append({"Model": model_name(k), "TP": mt["tp"], "FN": mt["fn"], "FP": mt["fp"],
                        "TN": mt["tn"], "Total": mt["tp"] + mt["fn"] + mt["fp"] + mt["tn"]})

    metrics = pd.DataFrame(rows).set_index("model")
    asc = cfg.RANK_METRIC in ("brier",)
    metrics["rank"] = metrics[cfg.RANK_METRIC].rank(ascending=asc, method="min").astype(int)
    metrics.to_csv(cfg.TABLES_DIR / "metrics_test.csv", **CSV_KW)

    table3 = metrics[["name"] + list(cfg.METRICS)].round(cfg.DECIMALS).rename(
        columns={"name": "Model", **cfg.METRICS})
    table3.to_csv(cfg.TABLES_DIR / "metrics_test_point.csv", index=False, **CSV_KW)
    t_fmt = pd.DataFrame(rows_fmt)
    t_fmt.to_csv(cfg.TABLES_DIR / "metrics_test_with_ci.csv", index=False, **CSV_KW)
    t_train = pd.DataFrame(rows_train)
    t_train.to_csv(cfg.TABLES_DIR / "metrics_train_apparent.csv", index=False, **CSV_KW)
    t_cv = pd.DataFrame(rows_cv)
    t_cv.to_csv(cfg.TABLES_DIR / "cv_summary_and_hyperparameters.csv", index=False, **CSV_KW)
    t_cm = pd.DataFrame(rows_cm)
    t_cm.to_csv(cfg.TABLES_DIR / "confusion_matrices.csv", index=False, **CSV_KW)
    cv_long = pd.DataFrame([{"model": r["key"], "fold": i + 1, "score": s}
                            for r in results for i, s in enumerate(r["fold_scores"])])
    cv_long.to_csv(cfg.ARTIFACTS_DIR / "cv_fold_scores.csv", index=False, **CSV_KW)

    ranking = metrics.sort_values("rank")
    best_key = ranking.index[0]
    perm_best = pd.read_csv(cfg.ARTIFACTS_DIR / f"permutation_{best_key}.csv")
    perm_best = perm_best[["feature", "label", "importance_mean", "importance_std"]]
    perm_best.round(5).to_csv(cfg.TABLES_DIR / "permutation_importance_best_model.csv", index=False, **CSV_KW)
    perm_all = pd.concat([pd.read_csv(cfg.ARTIFACTS_DIR / f"permutation_{r['key']}.csv")
                          .set_index("label")["importance_mean"].rename(model_name(r["key"]))
                          for r in results], axis=1)
    perm_all.round(5).to_csv(cfg.TABLES_DIR / "permutation_importance_all_models.csv", **CSV_KW)

    with pd.ExcelWriter(cfg.TABLES_DIR / "all_results.xlsx") as xw:
        t_fmt.to_excel(xw, sheet_name="Test metrics (95% CI)", index=False)
        table3.to_excel(xw, sheet_name="Test metrics", index=False)
        t_cm.to_excel(xw, sheet_name="Confusion matrices", index=False)
        t_cv.to_excel(xw, sheet_name="CV & hyperparameters", index=False)
        t_train.to_excel(xw, sheet_name="Train metrics (apparent)", index=False)
        perm_best.to_excel(xw, sheet_name=f"Permutation ({cfg.MODELS[best_key]['short']})", index=False)
        perm_all.to_excel(xw, sheet_name="Permutation (all models)")
        baseline.to_excel(xw, sheet_name="Baseline characteristics", index=False)
        quality.to_excel(xw, sheet_name="Data quality", index=False)

    log("")
    log(f"Ranking by {cfg.RANK_METRIC} (test set, n={len(y_test)}):")
    for k, r in ranking.iterrows():
        log(f"  {r['rank']}. {r['name']:<30} AUC {r['roc_auc']:.3f} "
            f"({r['roc_auc_lo']:.3f}-{r['roc_auc_hi']:.3f}) | acc {r['accuracy']:.3f} | "
            f"sens {r['sensitivity']:.3f} | spec {r['specificity']:.3f} | NPV {r['npv']:.3f}")
    log(f"Best model: {model_name(best_key)}")

    # ---------------------------------------------------------------- run info
    versions = {"python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    for mod in ("catboost", "tensorflow", "matplotlib", "scipy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t_start, 1),
        "versions": versions,
        "data": summary,
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "predictors": feats,
        "categorical_predictors": D.categorical_columns(),
        "best_model": best_key,
        "rank_metric": cfg.RANK_METRIC,
        "settings": {k: getattr(cfg, k) for k in (
            "RANDOM_STATE", "TEST_SIZE", "CV_FOLDS", "CV_SCORING", "DECISION_THRESHOLD",
            "OUT_OF_RANGE_ACTION", "NUMERIC_IMPUTE_STRATEGY", "CATEGORICAL_IMPUTE_STRATEGY",
            "NN_BACKEND", "NN_FIXED_PARAMS", "BOOTSTRAP_N", "CI_LEVEL", "PERM_N_REPEATS",
            "PERM_SCORING", "PERM_ON")},
        "best_params": {r["key"]: r["best_params"] for r in results},
    }
    (cfg.OUTPUT_DIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    # ---------------------------------------------------------------- figures
    log("Drawing figures ...")
    make_all_figures(log=log)
    log(f"Done in {time.time() - t_start:.0f}s. Results in {cfg.OUTPUT_DIR}")
    (cfg.OUTPUT_DIR / "run_log.txt").write_text("\n".join(_LOG_LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
