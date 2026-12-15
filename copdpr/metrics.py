"""Classification metrics, bootstrap confidence intervals and decision-curve analysis."""
import warnings

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)

import config as cfg


def _safe_div(a, b):
    return a / b if b else np.nan


def confusion_counts(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn))


def compute_metrics(y_true, y_prob, threshold=None):
    threshold = cfg.DECISION_THRESHOLD if threshold is None else threshold
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    c = confusion_counts(y_true, y_pred)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    prec = _safe_div(tp, tp + fp)
    two_classes = len(np.unique(y_true)) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {
            "accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
            "precision": prec,
            "sensitivity": sens,
            "specificity": spec,
            "npv": _safe_div(tn, tn + fn),
            "f1": _safe_div(2 * prec * sens, prec + sens) if not np.isnan(prec) else np.nan,
            "balanced_accuracy": np.nanmean([sens, spec]),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob) if two_classes else np.nan,
            "pr_auc": average_precision_score(y_true, y_prob) if two_classes else np.nan,
            "brier": brier_score_loss(y_true, y_prob),
        }
    out.update(c)
    return out


def bootstrap_ci(y_true, y_prob, n_boot=None, level=None, seed=None):
    """Percentile bootstrap CIs over test-set resamples. Returns {metric: (low, high)}."""
    n_boot = cfg.BOOTSTRAP_N if n_boot is None else n_boot
    level = cfg.CI_LEVEL if level is None else level
    rng = np.random.RandomState(cfg.RANDOM_STATE if seed is None else seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    samples = {k: [] for k in cfg.METRICS}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_metrics(y_true[idx], y_prob[idx])
        for k in samples:
            samples[k].append(m[k])
    a = (1 - level) / 2
    return {k: (float(np.nanpercentile(v, 100 * a)), float(np.nanpercentile(v, 100 * (1 - a))))
            for k, v in samples.items()}


def bootstrap_roc_band(y_true, y_prob, grid=None, n_boot=None, level=None, seed=None):
    """Pointwise bootstrap band for the ROC curve on a common FPR grid."""
    from sklearn.metrics import roc_curve
    grid = np.linspace(0, 1, 101) if grid is None else grid
    n_boot = cfg.BOOTSTRAP_N if n_boot is None else n_boot
    level = cfg.CI_LEVEL if level is None else level
    rng = np.random.RandomState(cfg.RANDOM_STATE if seed is None else seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    tprs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true[idx], y_prob[idx])
        t = np.interp(grid, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
    a = (1 - level) / 2
    tprs = np.array(tprs)
    return grid, np.percentile(tprs, 100 * a, axis=0), np.percentile(tprs, 100 * (1 - a), axis=0)


def decision_curve(y_true, y_prob, thresholds):
    """Net benefit of the model and of the treat-all strategy (Vickers & Elkin, 2006)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    prevalence = y_true.mean()
    nb_model, nb_all = [], []
    for t in thresholds:
        pred = y_prob >= t
        tp = np.sum(pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        w = t / (1 - t)
        nb_model.append(tp / n - fp / n * w)
        nb_all.append(prevalence - (1 - prevalence) * w)
    return np.array(nb_model), np.array(nb_all)
