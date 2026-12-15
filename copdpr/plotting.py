"""All figures. Every figure is drawn from files saved in results/ (never from live
models), so `python make_figures.py` can restyle everything without retraining.
All styling comes from config.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

import config as cfg  # noqa: E402
from copdpr.metrics import bootstrap_roc_band, decision_curve  # noqa: E402


# =============================================================================
# Style & helpers
# =============================================================================
def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(cfg.FONT_FAMILY),
        "font.size": cfg.FONT_SIZE,
        "axes.titlesize": cfg.TITLE_SIZE,
        "axes.titleweight": cfg.TITLE_WEIGHT,
        "axes.labelsize": cfg.AXIS_LABEL_SIZE,
        "axes.labelcolor": cfg.TEXT_COLOR,
        "axes.edgecolor": cfg.AXIS_COLOR,
        "axes.linewidth": 0.8,
        "axes.spines.top": not cfg.HIDE_TOP_RIGHT_SPINES,
        "axes.spines.right": not cfg.HIDE_TOP_RIGHT_SPINES,
        "axes.grid": cfg.SHOW_GRID,
        "axes.axisbelow": True,
        "grid.color": cfg.GRID_COLOR,
        "grid.linewidth": cfg.GRID_LINE_WIDTH,
        "xtick.labelsize": cfg.TICK_LABEL_SIZE,
        "ytick.labelsize": cfg.TICK_LABEL_SIZE,
        "xtick.color": cfg.SECONDARY_TEXT_COLOR,
        "ytick.color": cfg.SECONDARY_TEXT_COLOR,
        "text.color": cfg.TEXT_COLOR,
        "legend.fontsize": cfg.LEGEND_SIZE,
        "legend.frameon": cfg.LEGEND_FRAME,
        "lines.linewidth": cfg.LINE_WIDTH,
        "lines.markersize": cfg.MARKER_SIZE,
        "figure.facecolor": cfg.FIG_BACKGROUND,
        "axes.facecolor": cfg.FIG_BACKGROUND,
        "savefig.facecolor": cfg.FIG_BACKGROUND,
        "pdf.fonttype": 42,     # editable text in vector output
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_fig(fig, path_stem):
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in cfg.FIG_FORMATS:
        kw = dict(dpi=cfg.FIG_DPI, bbox_inches=cfg.FIG_BBOX, pad_inches=cfg.FIG_PAD_INCHES,
                  transparent=cfg.FIG_TRANSPARENT)
        if fmt in ("tif", "tiff"):
            kw["pil_kwargs"] = {"compression": cfg.TIFF_COMPRESSION}
        fig.savefig(path_stem.with_suffix(f".{fmt}"), format=fmt, **kw)
    plt.close(fig)


def _title(ax, text):
    if cfg.SHOW_TITLES and text:
        ax.set_title(text)


def _suptitle(fig, text):
    if cfg.SHOW_TITLES and text:
        fig.suptitle(text, fontsize=cfg.TITLE_SIZE, fontweight=cfg.TITLE_WEIGHT)


def _panel_label(ax, i):
    if cfg.SHOW_PANEL_LABELS and i < len(cfg.PANEL_LABELS):
        ax.text(-0.14, 1.04, cfg.PANEL_LABELS[i], transform=ax.transAxes,
                fontsize=cfg.PANEL_LABEL_SIZE, fontweight=cfg.PANEL_LABEL_WEIGHT, va="bottom")


def _style(key):
    return dict(color=cfg.MODEL_COLORS.get(key, "#333333"),
                linestyle=cfg.MODEL_LINESTYLES.get(key, "-"), linewidth=cfg.LINE_WIDTH)


def _cmap(ramp):
    return LinearSegmentedColormap.from_list("ramp", ramp)


def _ink_on(rgba):
    r, g, b = to_rgb(rgba)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return cfg.CM_TEXT_DARK if lum > 0.55 else cfg.CM_TEXT_LIGHT


def _legend(ax, inside_loc):
    if cfg.CURVE_LEGEND_POSITION == "below":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=cfg.CURVE_LEGEND_NCOL)
    else:
        ax.legend(loc=inside_loc)


def _f(x, d=None):
    d = cfg.LEGEND_DECIMALS if d is None else d
    return f"{x:.{d}f}"


# =============================================================================
# Loading saved results
# =============================================================================
class Results:
    def __init__(self, out_dir=None):
        out = Path(out_dir or cfg.OUTPUT_DIR)
        self.tables = out / "tables"
        self.art = out / "artifacts"
        self.fig = out / "figures"
        self.metrics = pd.read_csv(self.tables / "metrics_test.csv", index_col="model")
        self.pred = pd.read_csv(self.art / "predictions_test.csv")
        self.y = self.pred["y_true"].to_numpy()
        self.keys = [k for k in cfg.MODELS if k in self.metrics.index]
        self.cv = pd.read_csv(self.art / "cv_fold_scores.csv")
        info_file = out / "run_info.json"
        self.info = json.loads(info_file.read_text()) if info_file.exists() else {}

    def prob(self, key):
        return self.pred[f"prob_{key}"].to_numpy()

    def name(self, key):
        return cfg.MODELS[key]["name"]

    def ranked(self):
        """Model keys ordered best -> worst by cfg.RANK_METRIC."""
        ascending = cfg.RANK_METRIC in ("brier",)
        return self.metrics.sort_values(cfg.RANK_METRIC, ascending=ascending).index.tolist()

    def best(self, n=None):
        return self.ranked()[: (n or cfg.N_BEST_WORST)]

    def worst(self, n=None):
        r = self.ranked()
        return r[-(n or cfg.N_BEST_WORST):]

    def permutation(self, key):
        f = self.art / f"permutation_{key}.csv"
        return pd.read_csv(f) if f.exists() else None

    def learning_curve(self, key):
        f = self.art / f"learning_curve_{key}.csv"
        return pd.read_csv(f) if f.exists() else None

    def nn_history(self):
        f = self.art / "nn_history.csv"
        return pd.read_csv(f) if f.exists() else None


# =============================================================================
# Curve panels (ROC / PR / calibration / decision curve)
# =============================================================================
def _roc_panel(ax, R, keys, show_ci_band=False):
    for k in keys:
        p = R.prob(k)
        fpr, tpr, _ = roc_curve(R.y, p)
        auc = R.metrics.loc[k, "roc_auc"]
        lab = f"{R.name(k)} (AUC = {_f(auc)})"
        if cfg.LEGEND_SHOW_CI or (show_ci_band and len(keys) == 1):
            lab = (f"{R.name(k)}\nAUC = {_f(auc)} "
                   f"({_f(R.metrics.loc[k, 'roc_auc_lo'])}-{_f(R.metrics.loc[k, 'roc_auc_hi'])})")
        st = _style(k)
        if show_ci_band and cfg.DRAW_ROC_CI_BAND:
            g, lo, hi = bootstrap_roc_band(R.y, p)
            ax.fill_between(g, lo, hi, color=st["color"], alpha=cfg.CI_BAND_ALPHA, linewidth=0,
                            label=f"{int(cfg.CI_LEVEL * 100)}% CI (bootstrap)")
        ax.step(fpr, tpr, where="post", label=lab, **st)
    ax.plot([0, 1], [0, 1], linestyle=cfg.CHANCE_LINE_STYLE, color=cfg.CHANCE_LINE_COLOR,
            linewidth=cfg.CHANCE_LINE_WIDTH, label="Chance")
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="1 - Specificity (False positive rate)",
           ylabel="Sensitivity (True positive rate)")
    ax.set_aspect("equal")
    _legend(ax, cfg.LEGEND_LOC_ROC)


def _pr_panel(ax, R, keys):
    for k in keys:
        prec, rec, _ = precision_recall_curve(R.y, R.prob(k))
        ax.step(rec, prec, where="post",
                label=f"{R.name(k)} (AP = {_f(R.metrics.loc[k, 'pr_auc'])})", **_style(k))
    prev = R.y.mean()
    ax.axhline(prev, linestyle=cfg.CHANCE_LINE_STYLE, color=cfg.CHANCE_LINE_COLOR,
               linewidth=cfg.CHANCE_LINE_WIDTH, label=f"Prevalence ({prev:.2f})")
    ax.set(xlim=(-0.01, 1.01), ylim=(0, 1.02), xlabel="Recall (Sensitivity)",
           ylabel="Precision (PPV)")
    ax.set_aspect("equal")
    _legend(ax, "lower left")


def _calibration_panel(ax, R, keys):
    for k in keys:
        frac, mean_pred = calibration_curve(R.y, R.prob(k), n_bins=cfg.CALIBRATION_BINS,
                                            strategy=cfg.CALIBRATION_STRATEGY)
        ax.plot(mean_pred, frac, marker="o",
                label=f"{R.name(k)} (Brier = {_f(R.metrics.loc[k, 'brier'])})", **_style(k))
    ax.plot([0, 1], [0, 1], linestyle=cfg.CHANCE_LINE_STYLE, color=cfg.CHANCE_LINE_COLOR,
            linewidth=cfg.CHANCE_LINE_WIDTH, label="Perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Mean predicted probability",
           ylabel="Observed proportion effective")
    ax.set_aspect("equal")
    _legend(ax, "upper left")


def _dca_panel(ax, R, keys):
    t = np.arange(*cfg.DCA_THRESHOLDS)
    nb_all = None
    for k in keys:
        nb, nb_all = decision_curve(R.y, R.prob(k), t)
        ax.plot(t, nb, label=R.name(k), **_style(k))
    ax.plot(t, nb_all, color=cfg.SECONDARY_TEXT_COLOR, linewidth=cfg.CHANCE_LINE_WIDTH,
            label="Treat all")
    ax.axhline(0, color=cfg.CHANCE_LINE_COLOR, linestyle=cfg.CHANCE_LINE_STYLE,
               linewidth=cfg.CHANCE_LINE_WIDTH, label="Treat none")
    prev = R.y.mean()
    ax.set(xlim=(t[0], t[-1]), ylim=(-0.1, prev + 0.08), xlabel="Threshold probability",
           ylabel="Net benefit")
    _legend(ax, "upper right")


_PANELS = {
    "roc": (_roc_panel, "Receiver operating characteristic (ROC) curve"),
    "pr": (_pr_panel, "Precision-recall curve"),
    "calibration": (_calibration_panel, "Calibration curve"),
    "dca": (_dca_panel, "Decision curve analysis"),
}


def curve_figure(R, kind, keys, path, title_suffix=""):
    fn, title = _PANELS[kind]
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_SINGLE)
    if kind == "roc":
        fn(ax, R, keys, show_ci_band=(len(keys) == 1))
    else:
        fn(ax, R, keys)
    _title(ax, f"{title}{title_suffix}")
    save_fig(fig, path)


def best_vs_worst_figure(R, kind, path):
    fn, title = _PANELS[kind]
    n = cfg.N_BEST_WORST
    fig, axes = plt.subplots(1, 2, figsize=cfg.FIGSIZE_WIDE)
    for i, (ax, keys, sub) in enumerate(zip(axes, [R.best(), R.worst()],
                                            [f"Best {n} models", f"Worst {n} models"])):
        fn(ax, R, keys)
        _title(ax, sub)
        _panel_label(ax, i)
    _suptitle(fig, f"{title}: best {n} vs worst {n} models (ranked by {cfg.METRICS[cfg.RANK_METRIC]})")
    fig.tight_layout()
    save_fig(fig, path)


# =============================================================================
# Confusion matrices
# =============================================================================
def _cm_counts(R, key):
    m = R.metrics.loc[key]
    cm = {(1, 1): m["tp"], (1, 0): m["fn"], (0, 1): m["fp"], (0, 0): m["tn"]}
    order = list(cfg.CM_CLASS_ORDER)
    return np.array([[cm[(t, p)] for p in order] for t in order], dtype=int), order


def _cm_panel(ax, R, key, show_ylabel=True, show_xlabel=True):
    mat, order = _cm_counts(R, key)
    row_pct = mat / mat.sum(axis=1, keepdims=True) * 100
    cmap = _cmap(cfg.CM_COLOR_RAMP)
    ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            txt = f"{mat[i, j]}"
            if cfg.CM_SHOW_PERCENT:
                txt += f"\n({row_pct[i, j]:.1f}%)"
            ax.text(j, i, txt, ha="center", va="center", fontsize=cfg.ANNOTATION_SIZE,
                    color=_ink_on(cmap(row_pct[i, j] / 100)))
    names = [cfg.CLASS_NAMES[c] for c in order]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names, rotation=90, va="center")
    if show_xlabel:
        ax.set_xlabel("Predicted")
    if show_ylabel:
        ax.set_ylabel("Actual")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def confusion_matrix_figure(R, key, path):
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_CM)
    _cm_panel(ax, R, key)
    _title(ax, R.name(key))
    save_fig(fig, path)


def confusion_grid_figure(R, keys, path, title):
    n = len(keys)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    w, h = cfg.FIGSIZE_CM_GRID_CELL
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        _cm_panel(ax, R, keys[i], show_ylabel=(i % ncols == 0), show_xlabel=(i // ncols == nrows - 1))
        ax.set_title(R.name(keys[i]), fontsize=cfg.AXIS_LABEL_SIZE, fontweight="normal")
    _suptitle(fig, title)
    fig.tight_layout()
    save_fig(fig, path)


def confusion_table_figure(R, key, path):
    """Detailed confusion table with totals, sensitivity/specificity and PPV/NPV
    (the layout of manuscript Table-4)."""
    mat, order = _cm_counts(R, key)
    total = mat.sum()
    names = [cfg.CLASS_NAMES[c] for c in order]
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_CM_TABLE)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4.45)
    ax.axis("off")
    ax.invert_yaxis()
    lw = 0.8
    good, bad = cfg.CM_TABLE_GOOD_TEXT, cfg.CM_TABLE_BAD_TEXT
    fs = cfg.ANNOTATION_SIZE + 1

    def cell(x, y, color, w=1.0, h=1.0):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=cfg.CM_TABLE_BORDER_COLOR,
                               linewidth=lw))

    def txt(x, y, s, color=cfg.TEXT_COLOR, weight="bold", size=fs):
        ax.text(x, y, s, ha="center", va="center", color=color, fontsize=size, fontweight=weight)

    # title bar
    cell(0, 0, "#ffffff", w=4, h=0.45)
    txt(2, 0.225, "Test dataset" + (f" - {R.name(key)}" if cfg.SHOW_TITLES else ""))
    y0 = 0.45
    # header row
    cell(0, y0, cfg.CM_TABLE_HEADER_COLOR)
    ax.plot([0, 1], [y0, y0 + 1], color=cfg.CM_TABLE_BORDER_COLOR, linewidth=lw)
    txt(0.68, y0 + 0.3, "Model")
    txt(0.3, y0 + 0.72, "Patients")
    for j, nm in enumerate(names + ["SUM"]):
        cell(1 + j, y0, cfg.CM_TABLE_HEADER_COLOR)
        txt(1.5 + j, y0 + 0.5, nm)
    # body
    for i in range(2):
        y = y0 + 1 + i
        cell(0, y, cfg.CM_TABLE_HEADER_COLOR)
        txt(0.5, y + 0.5, names[i])
        for j in range(2):
            cell(1 + j, y, cfg.CM_TABLE_CORRECT_COLOR if i == j else cfg.CM_TABLE_WRONG_COLOR)
            txt(1.5 + j, y + 0.32, f"{mat[i, j]}")
            txt(1.5 + j, y + 0.66, f"{100 * mat[i, j] / total:.2f}%")
        rs = mat[i].sum()
        rate = mat[i, i] / rs if rs else np.nan
        cell(3, y, cfg.CM_TABLE_HEADER_COLOR)
        txt(3.5, y + 0.25, f"{rs}")
        txt(3.5, y + 0.55, f"{100 * rate:.2f}%", color=good)
        txt(3.5, y + 0.8, f"{100 * (1 - rate):.2f}%", color=bad)
    # sums row
    y = y0 + 3
    cell(0, y, cfg.CM_TABLE_HEADER_COLOR)
    txt(0.5, y + 0.5, "SUM")
    for j in range(2):
        cs = mat[:, j].sum()
        rate = mat[j, j] / cs if cs else np.nan
        cell(1 + j, y, cfg.CM_TABLE_HEADER_COLOR)
        txt(1.5 + j, y + 0.25, f"{cs}")
        txt(1.5 + j, y + 0.55, f"{100 * rate:.2f}%", color=good)
        txt(1.5 + j, y + 0.8, f"{100 * (1 - rate):.2f}%", color=bad)
    correct = np.trace(mat)
    cell(3, y, cfg.CM_TABLE_TOTAL_COLOR)
    txt(3.5, y + 0.25, f"{correct} / {total}")
    txt(3.5, y + 0.55, f"{100 * correct / total:.2f}%", color=good)
    txt(3.5, y + 0.8, f"{100 * (1 - correct / total):.2f}%", color=bad)
    save_fig(fig, path)


# =============================================================================
# Single-model diagnostics
# =============================================================================
def score_distribution_figure(R, key, path):
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_SINGLE)
    p = R.prob(key)
    bins = np.linspace(0, 1, cfg.HIST_BINS + 1)
    for c in (0, 1):
        ax.hist(p[R.y == c], bins=bins, alpha=cfg.HIST_ALPHA, color=cfg.CLASS_COLORS[c],
                edgecolor="white", linewidth=0.5, label=f"Actual {cfg.CLASS_NAMES[c]} (n={np.sum(R.y == c)})")
    ax.axvline(cfg.DECISION_THRESHOLD, color=cfg.TEXT_COLOR, linestyle=cfg.CHANCE_LINE_STYLE,
               linewidth=cfg.CHANCE_LINE_WIDTH, label=f"Threshold = {cfg.DECISION_THRESHOLD:g}")
    ax.set(xlim=(0, 1), xlabel=f"Predicted probability of '{cfg.CLASS_NAMES[1]}'", ylabel="Patients")
    ax.legend(loc="upper left")
    _title(ax, f"{R.name(key)}: predicted probabilities")
    save_fig(fig, path)


def learning_curve_figure(R, key, path):
    lc = R.learning_curve(key)
    if lc is None:
        return
    st = _style(key)
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_SINGLE)
    x = lc["train_size"]
    ax.plot(x, lc["train_mean"], marker="o", color=st["color"], linestyle="--",
            linewidth=cfg.LINE_WIDTH, label="Training")
    ax.fill_between(x, lc["train_mean"] - lc["train_std"], lc["train_mean"] + lc["train_std"],
                    color=st["color"], alpha=cfg.CI_BAND_ALPHA, linewidth=0)
    ax.plot(x, lc["val_mean"], marker="s", color=cfg.TEXT_COLOR, linestyle="-",
            linewidth=cfg.LINE_WIDTH, label=f"Cross-validation ({cfg.CV_FOLDS}-fold)")
    ax.fill_between(x, lc["val_mean"] - lc["val_std"], lc["val_mean"] + lc["val_std"],
                    color=cfg.TEXT_COLOR, alpha=cfg.CI_BAND_ALPHA, linewidth=0)
    ax.set(xlabel="Training samples", ylabel=cfg.METRICS.get(cfg.CV_SCORING, cfg.CV_SCORING),
           ylim=(min(0.4, lc["val_mean"].min() - 0.1), 1.02))
    ax.legend(loc="lower right")
    _title(ax, f"{R.name(key)}: learning curve")
    save_fig(fig, path)


def nn_history_figure(R, path):
    h = R.nn_history()
    if h is None:
        return
    st = _style("nn")
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_SINGLE)
    ep = np.arange(1, len(h) + 1)
    ax.plot(ep, h["loss"], color=st["color"], label="Training loss")
    if "val_loss" in h:
        ax.plot(ep, h["val_loss"], color=cfg.TEXT_COLOR, linestyle="--", label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.legend(loc="upper right")
    _title(ax, f"{R.name('nn')}: training history (final refit)")
    save_fig(fig, path)


def _importance_bars(ax, df, highlight_idx=None):
    vals = df["importance_mean"].to_numpy()
    colors = np.where(vals >= 0, cfg.IMPORTANCE_POS_COLOR, cfg.IMPORTANCE_NEG_COLOR).astype(object)
    if highlight_idx is not None:
        mask = np.ones(len(df), bool)
        mask[list(highlight_idx)] = False
        colors[mask] = cfg.IMPORTANCE_MUTED_COLOR
    y = np.arange(len(df))
    xerr = df["importance_std"].to_numpy() if cfg.SHOW_IMPORTANCE_ERRORBARS else None
    ax.barh(y, vals, color=colors, xerr=xerr, height=0.7,
            error_kw=dict(ecolor=cfg.BAR_ERROR_COLOR, elinewidth=0.7, capsize=1.5))
    ax.set_yticks(y, df["label"])
    ax.axvline(0, color=cfg.AXIS_COLOR, linewidth=0.8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Mean decrease in {cfg.METRICS.get(cfg.PERM_SCORING, cfg.PERM_SCORING)} "
                  f"(permutation, {cfg.PERM_N_REPEATS} repeats)")


def importance_full_figure(R, key, path):
    df = R.permutation(key)
    if df is None:
        return
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    n = cfg.PERM_TOP_N
    hl = list(range(min(n, len(df)))) + list(range(max(len(df) - n, 0), len(df)))
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_IMPORTANCE_FULL)
    _importance_bars(ax, df, hl)
    _title(ax, f"{R.name(key)}: permutation feature importance (top {n} & bottom {n} highlighted)")
    save_fig(fig, path)


def importance_top_bottom_figure(R, key, path):
    df = R.permutation(key)
    if df is None:
        return
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    n = cfg.PERM_TOP_N
    top, bottom = df.head(n), df.tail(n)
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_IMPORTANCE_TOPN)
    sub = pd.concat([top, bottom]).reset_index(drop=True)
    vals = sub["importance_mean"].to_numpy()
    y = np.r_[np.arange(len(top)), np.arange(len(bottom)) + len(top) + 0.8]  # gap between groups
    colors = np.where(vals >= 0, cfg.IMPORTANCE_POS_COLOR, cfg.IMPORTANCE_NEG_COLOR)
    xerr = sub["importance_std"].to_numpy() if cfg.SHOW_IMPORTANCE_ERRORBARS else None
    ax.barh(y, vals, color=colors, xerr=xerr, height=0.7,
            error_kw=dict(ecolor=cfg.BAR_ERROR_COLOR, elinewidth=0.7, capsize=1.5))
    ax.set_yticks(y, sub["label"])
    ax.axvline(0, color=cfg.AXIS_COLOR, linewidth=0.8)
    ax.axhline(len(top) - 0.5 + 0.4, color=cfg.AXIS_COLOR, linestyle=":", linewidth=0.8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    xmax = np.nanmax(np.abs(vals) + (xerr if xerr is not None else 0)) or 0.01
    ax.text(1.0, len(top) / 2 - 0.5, f"Top {n}", transform=ax.get_yaxis_transform(), ha="right",
            va="center", color=cfg.SECONDARY_TEXT_COLOR, fontsize=cfg.ANNOTATION_SIZE)
    ax.text(1.0, len(top) + 0.8 + len(bottom) / 2 - 0.5, f"Bottom {n}",
            transform=ax.get_yaxis_transform(), ha="right", va="center",
            color=cfg.SECONDARY_TEXT_COLOR, fontsize=cfg.ANNOTATION_SIZE)
    ax.set_xlim(min(-0.1 * xmax, np.nanmin(vals) * 1.3), xmax * 1.15)
    ax.set_xlabel(f"Mean decrease in {cfg.METRICS.get(cfg.PERM_SCORING, cfg.PERM_SCORING)} "
                  f"(permutation, {cfg.PERM_N_REPEATS} repeats)")
    _title(ax, f"{R.name(key)}: permutation feature importance (top {n} and bottom {n})")
    save_fig(fig, path)


# =============================================================================
# Model comparison
# =============================================================================
def metrics_bar_figure(R, path):
    metrics = [m for m in cfg.BAR_CHART_METRICS if m in R.metrics.columns]
    keys = R.keys
    nk = len(keys)
    width = 0.8 / nk
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_BAR)
    for i, k in enumerate(keys):
        vals = R.metrics.loc[k, metrics].to_numpy(dtype=float)
        err = None
        if cfg.SHOW_BAR_ERRORBARS:
            lo = R.metrics.loc[k, [f"{m}_lo" for m in metrics]].to_numpy(dtype=float)
            hi = R.metrics.loc[k, [f"{m}_hi" for m in metrics]].to_numpy(dtype=float)
            err = np.vstack([vals - lo, hi - vals])
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width, color=cfg.MODEL_COLORS[k],
               edgecolor=cfg.BAR_EDGE_COLOR, linewidth=0.6, label=R.name(k), yerr=err,
               error_kw=dict(ecolor=cfg.BAR_ERROR_COLOR, elinewidth=0.6, capsize=cfg.BAR_ERROR_CAPSIZE))
    ax.set_xticks(x, [cfg.METRICS[m] for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (test set)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    note = f"Error bars: {int(cfg.CI_LEVEL * 100)}% bootstrap CI" if cfg.SHOW_BAR_ERRORBARS else ""
    _title(ax, f"Model performance on the test set (n={len(R.y)}). {note}")
    save_fig(fig, path)


def metrics_heatmap_figure(R, path):
    metrics = [m for m in cfg.METRICS if m != "brier"]
    keys = R.ranked()
    data = R.metrics.loc[keys, metrics].to_numpy(dtype=float)
    cmap = _cmap(cfg.METRIC_HEATMAP_RAMP)
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_HEATMAP)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.{cfg.DECIMALS}f}", ha="center", va="center",
                    fontsize=cfg.ANNOTATION_SIZE,
                    color=cfg.SECONDARY_TEXT_COLOR if np.isnan(v) else _ink_on(cmap(np.clip(v, 0, 1))))
    ax.set_xticks(range(len(metrics)), [cfg.METRICS[m] for m in metrics], rotation=35, ha="right")
    ax.set_yticks(range(len(keys)), [R.name(k) for k in keys])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    _title(ax, f"Test-set metrics (rows ranked by {cfg.METRICS[cfg.RANK_METRIC]})")
    save_fig(fig, path)


def cv_boxplot_figure(R, path):
    keys = R.keys
    data = [R.cv.loc[R.cv["model"] == k, "score"].to_numpy() for k in keys]
    fig, ax = plt.subplots(figsize=cfg.FIGSIZE_BOXPLOT)
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=cfg.TEXT_COLOR, linewidth=1.2))
    rng = np.random.RandomState(0)
    for i, (k, d) in enumerate(zip(keys, data)):
        bp["boxes"][i].set(facecolor=cfg.MODEL_COLORS[k], alpha=0.35, edgecolor=cfg.MODEL_COLORS[k])
        ax.scatter(np.full(len(d), i + 1) + rng.uniform(-0.08, 0.08, len(d)), d, s=14,
                   color=cfg.MODEL_COLORS[k], edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(i + 1, R.metrics.loc[k, cfg.CV_SCORING] if cfg.CV_SCORING in R.metrics else np.nan,
                   marker="D", s=22, color=cfg.TEXT_COLOR, zorder=4,
                   label="Test set" if i == 0 else None)
    ax.set_xticks(range(1, len(keys) + 1), [cfg.MODELS[k]["short"] for k in keys])
    ax.set_ylabel(cfg.METRICS.get(cfg.CV_SCORING, cfg.CV_SCORING))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _title(ax, f"{cfg.CV_FOLDS}-fold cross-validation (training set) vs test set")
    save_fig(fig, path)


# =============================================================================
# Driver
# =============================================================================
def make_all_figures(out_dir=None, log=print):
    apply_style()
    R = Results(out_dir)
    F = R.fig
    n = cfg.N_BEST_WORST
    best_key = R.ranked()[0]
    log(f"  figures -> {F}  (dpi={cfg.FIG_DPI}, formats={cfg.FIG_FORMATS})")

    # --- per model -------------------------------------------------------------
    for k in R.keys:
        d = F / "per_model" / k
        curve_figure(R, "roc", [k], d / "roc_curve", f" - {R.name(k)}")
        curve_figure(R, "pr", [k], d / "pr_curve", f" - {R.name(k)}")
        curve_figure(R, "calibration", [k], d / "calibration_curve", f" - {R.name(k)}")
        curve_figure(R, "dca", [k], d / "decision_curve", f" - {R.name(k)}")
        confusion_matrix_figure(R, k, d / "confusion_matrix")
        confusion_table_figure(R, k, d / "confusion_table")
        score_distribution_figure(R, k, d / "score_distribution")
        importance_full_figure(R, k, d / "permutation_importance_all")
        importance_top_bottom_figure(R, k, d / "permutation_importance_top_bottom")
        learning_curve_figure(R, k, d / "learning_curve")
    if "nn" in R.keys:
        nn_history_figure(R, F / "per_model" / "nn" / "training_history")

    # --- comparisons -------------------------------------------------------------
    C = F / "comparison"
    for kind in ("roc", "pr", "calibration", "dca"):
        curve_figure(R, kind, R.ranked(), C / f"{kind}_all_models", " - all models")
        curve_figure(R, kind, R.best(), C / f"{kind}_best{n}", f" - best {n} models")
        curve_figure(R, kind, R.worst(), C / f"{kind}_worst{n}", f" - worst {n} models")
        best_vs_worst_figure(R, kind, C / f"{kind}_best{n}_vs_worst{n}")
    confusion_grid_figure(R, R.ranked(), C / "confusion_matrices_all_models",
                          "Confusion matrices (test set), ranked")
    confusion_grid_figure(R, R.best(), C / f"confusion_matrices_best{n}", f"Best {n} models")
    confusion_grid_figure(R, R.worst(), C / f"confusion_matrices_worst{n}", f"Worst {n} models")
    metrics_bar_figure(R, C / "metrics_bar_chart")
    metrics_heatmap_figure(R, C / "metrics_heatmap")
    cv_boxplot_figure(R, C / "cv_scores_boxplot")

    # --- manuscript-ready copies for the best model -------------------------------
    M = F / "manuscript"
    confusion_table_figure(R, best_key, M / "confusion_table_best_model")
    importance_top_bottom_figure(R, best_key, M / "permutation_importance_best_model")
    best_vs_worst_figure(R, "roc", M / f"roc_best{n}_vs_worst{n}")
    curve_figure(R, "roc", R.best(), M / f"roc_best{n}", f" - best {n} models")
    curve_figure(R, "roc", R.worst(), M / f"roc_worst{n}", f" - worst {n} models")
    log(f"  best model by {cfg.RANK_METRIC}: {R.name(best_key)}")
