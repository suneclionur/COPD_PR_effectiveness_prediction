"""
Central configuration for the COPD pulmonary-rehabilitation (PR) effectiveness
prediction study.

EVERY tunable value of the pipeline lives in this file: data columns and their
plausibility limits, preprocessing choices, model hyper-parameter grids,
evaluation settings and *all* figure styling (DPI, file formats, fonts, sizes,
colours, line widths ...). Change a value here and re-run:

    python main.py           -> retrain everything, save results and figures
    python make_figures.py   -> only regenerate figures from saved results
                                (e.g. when a publisher asks for another DPI,
                                format, font or colour scheme)
"""
from pathlib import Path

# =============================================================================
# 1. PATHS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "pulrehall.csv"
OUTPUT_DIR = BASE_DIR / "results"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"      # raw arrays used to (re)draw figures

# =============================================================================
# 2. REPRODUCIBILITY / GENERAL
# =============================================================================
RANDOM_STATE = 42
N_JOBS = -1                 # CPU cores for grid search / permutation importance (-1 = all)
VERBOSE = 1                 # 0 = silent, 1 = progress messages

# =============================================================================
# 3. DATA DEFINITION
# =============================================================================
TARGET = "reh_effective"    # 1 = >= 30 m improvement in 6MWD (effective), 0 = ineffective
CLASS_NAMES = {0: "Ineffective", 1: "Effective"}
POSITIVE_CLASS = 1

# One entry per column of pulrehall.csv.
#   label   : display name used in every table / figure
#   kind    : "numeric" or "categorical" (categorical -> one-hot for models that need it)
#   range   : clinically plausible [min, max]; values outside are handled by
#             OUT_OF_RANGE_ACTION (limits taken from the original study code)
#   use     : True -> used as a model predictor
FEATURES = {
    # --- Demographics & history -------------------------------------------
    "yas":                 dict(label="Age",                      kind="numeric",     range=(18, 85),    use=True),
    "cinsiyet":            dict(label="Sex (male)",               kind="categorical", range=(0, 1),      use=True),
    "bki":                 dict(label="BMI",                      kind="numeric",     range=(15, 45),    use=True),
    "paket_yil":           dict(label="Smoking (pack-years)",     kind="numeric",     range=(0, 200),    use=True),
    "active_smoker":       dict(label="Active smoker",            kind="categorical", range=(0, 1),      use=True),
    "smoke_history":       dict(label="Smoking history",          kind="categorical", range=(0, 1),      use=True),
    # --- Treatment (not in the manuscript, >30 % missing -> off by default) --
    "o2":                  dict(label="Long-term O2 therapy",     kind="categorical", range=(0, 1),      use=False),
    "bipap":               dict(label="BiPAP",                    kind="categorical", range=(0, 1),      use=False),
    "konst":               dict(label="konst",                    kind="categorical", range=(0, 1),      use=False),
    "o2tup":               dict(label="O2 cylinder",              kind="categorical", range=(0, 1),      use=False),
    "nebul":               dict(label="Nebulizer",                kind="categorical", range=(0, 1),      use=False),
    # --- Healthcare utilisation ---------------------------------------------
    "acil_basvuru_sayisi": dict(label="Emergency admissions",     kind="numeric",     range=(0, 20),     use=True),
    "yatis_sayisi":        dict(label="Hospitalizations",         kind="numeric",     range=(0, 20),     use=True),
    # --- Pulmonary function & blood gas ---------------------------------------
    "fev1":                dict(label="FEV1 (% pred.)",           kind="numeric",     range=(10, 120),   use=True),
    "fev1_fvc":            dict(label="FEV1/FVC",                 kind="numeric",     range=(20, 120),   use=True),
    "tlco":                dict(label="TLCO",                     kind="numeric",     range=(0, 120),    use=False),
    "evre":                dict(label="GOLD stage",               kind="categorical", range=(1, 4),      use=False),
    "po2":                 dict(label="PaO2",                     kind="numeric",     range=(30, 110),   use=True),
    "pco2":                dict(label="PaCO2",                    kind="numeric",     range=(20, 100),   use=True),
    "o2sat":               dict(label="O2 saturation",            kind="numeric",     range=(60, 100),   use=True),
    "ph":                  dict(label="pH",                       kind="numeric",     range=(7.2, 7.7),  use=True),
    # --- 6-minute walk test ---------------------------------------------------
    "6dyt_mesafe":         dict(label="6MWD (baseline)",          kind="numeric",     range=(40, 600),   use=True),
    "borg_diff":           dict(label="Borg difference",          kind="numeric",     range=(0, 10),     use=True),
    "nabiz_diff":          dict(label="Pulse difference",         kind="numeric",     range=(-30, 60),   use=True),
    "sat_diff":            dict(label="Saturation difference",    kind="numeric",     range=(-5, 30),    use=True),
    # --- Quality of life --------------------------------------------------------
    "sgrq_symptom":        dict(label="SGRQ Symptoms",            kind="numeric",     range=(0, 100),    use=True),
    "sgrq_acitivity":      dict(label="SGRQ Activity",            kind="numeric",     range=(0, 100),    use=True),
    "sgrq_effect":         dict(label="SGRQ Impacts",             kind="numeric",     range=(0, 100),    use=True),
    "sgrq_total":          dict(label="SGRQ Total",               kind="numeric",     range=(0, 100),    use=True),
    "sf36_fiz_fonk":       dict(label="SF-36 Physical Functioning", kind="numeric",   range=(0, 100),    use=True),
    "sf36_sosyal_fonk":    dict(label="SF-36 Social Functioning", kind="numeric",     range=(0, 100),    use=True),
    "sf36_fiz_rol_fonk":   dict(label="SF-36 Role-Physical",      kind="numeric",     range=(0, 100),    use=True),
    "sf36_emot_fonk":      dict(label="SF-36 Role-Emotional",     kind="numeric",     range=(0, 100),    use=True),
    "sf36_genel_sag":      dict(label="SF-36 General Health",     kind="numeric",     range=(0, 100),    use=True),
    "sf36_mental_sag":     dict(label="SF-36 Mental Health",      kind="numeric",     range=(0, 100),    use=True),
    "sf36_pain":           dict(label="SF-36 Bodily Pain",        kind="numeric",     range=(0, 100),    use=True),
    "sf36_vitalite":       dict(label="SF-36 Vitality",           kind="numeric",     range=(0, 100),    use=True),
    "hada":                dict(label="HADS Anxiety",             kind="numeric",     range=(0, 21),     use=True),
    "hadd":                dict(label="HADS Depression",          kind="numeric",     range=(0, 21),     use=True),
    "mrc":                 dict(label="MRC Dyspnea",              kind="categorical", range=(1, 6),      use=True),
}

# What to do with values outside FEATURES[...]["range"]:
#   "nan"    -> treat as implausible / data-entry error, set missing, then impute
#   "clip"   -> winsorise to the range limits
#   "ignore" -> leave untouched
OUT_OF_RANGE_ACTION = "nan"
DROP_DUPLICATE_ROWS = True

# Imputation (fitted on the training folds only, inside the pipeline -> no leakage)
NUMERIC_IMPUTE_STRATEGY = "median"
CATEGORICAL_IMPUTE_STRATEGY = "most_frequent"

# =============================================================================
# 4. SPLIT & VALIDATION
# =============================================================================
TEST_SIZE = 0.20             # 80 % train / 20 % test (stratified) -> n_test = 62
CV_FOLDS = 5                 # stratified k-fold CV on the training set for tuning
CV_SCORING = "roc_auc"       # metric optimised during hyper-parameter search
DECISION_THRESHOLD = 0.50    # probability cut-off for the "Effective" class

# =============================================================================
# 5. MODELS
# =============================================================================
# key -> settings. Order here = order in every table and figure.
#   scale  : min-max normalisation of numeric features (manuscript Table-1)
#   onehot : one-hot encoding of categorical features      (manuscript Table-1)
#   grid   : hyper-parameter grid searched with CV (keys are estimator params)
#   n_jobs : parallel jobs for this model's grid search (TensorFlow -> 1)
MODELS = {
    "lr": dict(
        name="Logistic Regression", short="LR", enabled=True, scale=True, onehot=True, n_jobs=N_JOBS,
        grid={
            "C": [0.001, 0.01, 0.1, 1, 10, 100],
            "penalty": ["l1", "l2"],
            "class_weight": [None, "balanced"],
        },
    ),
    "nb": dict(
        name="Naive Bayes", short="NB", enabled=True, scale=True, onehot=True, n_jobs=N_JOBS,
        grid={
            "var_smoothing": [1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1],
        },
    ),
    "svm": dict(
        name="Support Vector Machine (SVM)", short="SVM", enabled=True, scale=True, onehot=True, n_jobs=N_JOBS,
        grid={
            "kernel": ["rbf", "linear"],
            "C": [0.1, 1, 10, 100],
            "gamma": ["scale", 0.01, 0.1, 1],
            "class_weight": [None, "balanced"],
        },
    ),
    "rf": dict(
        name="Random Forest", short="RF", enabled=True, scale=False, onehot=True, n_jobs=N_JOBS,
        grid={
            "n_estimators": [300, 600],
            "max_depth": [None, 4, 8],
            "min_samples_leaf": [1, 3, 5],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, "balanced"],
        },
    ),
    "catboost": dict(
        name="CatBoost", short="CatBoost", enabled=True, scale=False, onehot=False, n_jobs=N_JOBS,
        grid={
            "depth": [4, 6],
            "learning_rate": [0.03, 0.1],
            "iterations": [300, 600],
            "l2_leaf_reg": [1, 5, 10],
        },
    ),
    "nn": dict(
        name="Neural Network", short="NN", enabled=True, scale=True, onehot=True, n_jobs=1,
        grid={
            "hidden_layers": [(32,), (64, 32)],
            "dropout": [0.0, 0.3],
            "learning_rate": [1e-3, 1e-2],
        },
    ),
}

# Neural-network backend: "keras" (as stated in the manuscript) or "sklearn" (MLPClassifier)
NN_BACKEND = "keras"
NN_FIXED_PARAMS = dict(          # fixed (non-searched) Keras settings
    l2=1e-3,
    epochs=300,
    batch_size=32,
    early_stopping=True,
    patience=25,
    validation_split=0.15,
    activation="relu",
)

# =============================================================================
# 6. EVALUATION
# =============================================================================
RANK_METRIC = "roc_auc"          # metric used to pick the best model and best/worst-N
N_BEST_WORST = 3                 # "best 3 / worst 3" figures
BOOTSTRAP_N = 2000               # bootstrap resamples of the test set for 95 % CIs
CI_LEVEL = 0.95

PERM_N_REPEATS = 30              # permutation feature importance
PERM_SCORING = "roc_auc"
PERM_ON = "test"                 # "test" or "train"
PERM_TOP_N = 5                   # top-N and bottom-N features highlighted

RUN_LEARNING_CURVES = True
LEARNING_CURVE_SIZES = (0.2, 0.36, 0.52, 0.68, 0.84, 1.0)

CALIBRATION_BINS = 5             # small test set -> few bins
CALIBRATION_STRATEGY = "quantile"  # "quantile" (equal-count bins) or "uniform"
DCA_THRESHOLDS = (0.05, 0.95, 0.01)  # decision-curve threshold grid (start, stop, step)

# Metrics written to the result tables (key -> display name), in this order
METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision (PPV)",
    "sensitivity": "Sensitivity (Recall)",
    "specificity": "Specificity",
    "npv": "NPV",
    "f1": "F1-score",
    "balanced_accuracy": "Balanced accuracy",
    "mcc": "MCC",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "brier": "Brier score",
}
# Metrics shown in the comparison bar chart (manuscript Table-3 set)
BAR_CHART_METRICS = ["accuracy", "precision", "sensitivity", "specificity", "roc_auc"]
DECIMALS = 3                     # rounding in tables

# Baseline characteristics table (manuscript Table-2)
BASELINE_ALPHA = 0.05            # significance level
BASELINE_NORMALITY_ALPHA = 0.05  # Shapiro-Wilk threshold for choosing t-test vs Mann-Whitney
BASELINE_TTEST_EQUAL_VAR = True  # False -> Welch's t-test
BASELINE_AS_CONTINUOUS = ["mrc"] # ordinal categorical columns summarised as mean (SD) like the manuscript
BASELINE_INCLUDE_UNUSED = False  # True -> also describe columns with use=False

# =============================================================================
# 6b. SEED SEARCH  (seed_search.py: metrics only, no figures; CLI flags override)
# =============================================================================
SEED_SEARCH_START = 0            # first seed (inclusive)
SEED_SEARCH_STOP = 99            # last seed (inclusive)
SEED_SEARCH_STEP = 1
SEED_SEARCH_SCOPE = "all"        # "all"   -> seed drives split, CV folds, models (= changing RANDOM_STATE)
                                 # "split" -> seed drives only the train/test split; CV/models keep RANDOM_STATE
SEED_SEARCH_OUTPUT = BASE_DIR / "seed_search" / "seed_search_results.csv"  # rows are appended
SEED_SEARCH_SKIP_DONE = True     # skip (seed, scope, model) rows already in the output file
SEED_SEARCH_BOOTSTRAP_N = 0      # >0 -> also write bootstrap CIs (slower); 0 -> point estimates only
SEED_SEARCH_TIME_LIMIT = None    # seconds -> timer mode: continue after the last searched seed and stop
                                 # once this much time has passed (checked after each seed); None -> off

# =============================================================================
# 7. FIGURE STYLE  (everything a publisher might ask to change)
# =============================================================================
FIG_DPI = 300
FIG_FORMATS = ("png",)           # any of "png", "tiff", "pdf", "svg", "eps", "jpg"
FIG_TRANSPARENT = False
FIG_BBOX = "tight"
FIG_PAD_INCHES = 0.05
FIG_BACKGROUND = "#ffffff"
TIFF_COMPRESSION = "tiff_lzw"    # used only when "tiff" is in FIG_FORMATS

SHOW_TITLES = True               # many journals want titles in the caption only -> False
PANEL_LABELS = ("A", "B", "C", "D", "E", "F")   # used on multi-panel figures
SHOW_PANEL_LABELS = True

# --- Fonts ---------------------------------------------------------------------
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]   # first available is used
FONT_SIZE = 9                    # base size (pt)
TITLE_SIZE = 10
AXIS_LABEL_SIZE = 9
TICK_LABEL_SIZE = 8
LEGEND_SIZE = 8
ANNOTATION_SIZE = 8              # numbers inside confusion matrices, bar labels ...
PANEL_LABEL_SIZE = 12
TITLE_WEIGHT = "bold"
PANEL_LABEL_WEIGHT = "bold"

# --- Figure sizes (inches, width x height) -----------------------------------------
FIGSIZE_SINGLE = (3.5, 4.4)      # one-column figure (ROC, PR, calibration ...)
FIGSIZE_WIDE = (7.0, 4.6)        # two-panel, two-column figure (legends sit below the axes)
FIGSIZE_CM = (3.2, 2.9)          # single confusion matrix
FIGSIZE_CM_TABLE = (4.6, 3.8)    # detailed confusion table (manuscript Table-4 style)
FIGSIZE_CM_GRID_CELL = (2.6, 2.5)  # per-panel size in confusion-matrix grids
FIGSIZE_BAR = (7.0, 3.6)         # metrics comparison bar chart
FIGSIZE_HEATMAP = (7.0, 3.2)     # metrics heat-map
FIGSIZE_IMPORTANCE_FULL = (6.0, 7.5)
FIGSIZE_IMPORTANCE_TOPN = (5.5, 3.6)
FIGSIZE_BOXPLOT = (5.5, 3.3)

# --- Lines & markers ---------------------------------------------------------------
LINE_WIDTH = 1.6
CHANCE_LINE_WIDTH = 1.0
CHANCE_LINE_STYLE = "--"
CHANCE_LINE_COLOR = "#8c8c8c"
MARKER_SIZE = 5
CI_BAND_ALPHA = 0.15             # shaded confidence bands
DRAW_ROC_CI_BAND = True          # bootstrap band on single-model ROC figures

# --- Axes, grid, spines --------------------------------------------------------------
AXIS_COLOR = "#c2c2c2"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
SHOW_GRID = True
GRID_COLOR = "#e7e7e7"
GRID_LINE_WIDTH = 0.6
HIDE_TOP_RIGHT_SPINES = True
LEGEND_FRAME = False
CURVE_LEGEND_POSITION = "below"  # "below" the axes (never covers curves) or "inside"
CURVE_LEGEND_NCOL = 1
LEGEND_LOC_ROC = "lower right"   # used when CURVE_LEGEND_POSITION = "inside"
LEGEND_DECIMALS = 3              # decimals of AUC / AP / Brier shown in legends
LEGEND_SHOW_CI = False           # True -> add the 95 % CI to every curve legend entry
CM_CLASS_ORDER = (1, 0)          # row/column order in confusion matrices (1 = Effective first)

# --- Colours -----------------------------------------------------------------------------
# One fixed colour per model (a model keeps its colour in every figure, including
# best-3 / worst-3 plots). Colour-blind-safe categorical palette, validated order.
MODEL_COLORS = {
    "lr": "#257de0",        # blue
    "nb": "#f47230",        # orange
    "svm": "#00b894",       # aqua
    "rf": "#f2a600",        # yellow
    "catboost": "#ee7fac",  # magenta
    "nn": "#008a17",        # green
}
# Secondary encoding so curves stay distinguishable in grey-scale print
MODEL_LINESTYLES = {
    "lr": "-",
    "nb": "--",
    "svm": "-.",
    "rf": "-",
    "catboost": ":",
    "nn": (0, (5, 1, 1, 1)),
}
# Confusion-matrix heat-map: single-hue sequential ramp (light -> dark)
CM_COLOR_RAMP = ["#f2f7fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CM_TEXT_LIGHT = "#ffffff"
CM_TEXT_DARK = "#191919"
CM_SHOW_PERCENT = True           # show row-% under the counts
# Detailed confusion table (manuscript Table-4 style)
CM_TABLE_CORRECT_COLOR = "#c9efcf"   # correct-classification cells
CM_TABLE_WRONG_COLOR = "#f9caca"     # misclassification cells
CM_TABLE_HEADER_COLOR = "#f2f2f2"
CM_TABLE_TOTAL_COLOR = "#e4f6e7"
CM_TABLE_GOOD_TEXT = "#006c10"       # e.g. sensitivity / PPV text
CM_TABLE_BAD_TEXT = "#c62828"        # complements (1 - metric)
CM_TABLE_BORDER_COLOR = "#191919"
# Permutation importance bars
IMPORTANCE_POS_COLOR = "#257de0"     # features that help the model
IMPORTANCE_NEG_COLOR = "#ec4647"     # features whose shuffling *improves* the model
IMPORTANCE_MUTED_COLOR = "#c8c8c8"   # non-highlighted features in the full plot
SHOW_IMPORTANCE_ERRORBARS = True
# Metrics heat-map (sequential)
METRIC_HEATMAP_RAMP = CM_COLOR_RAMP
# Score distribution histogram (by true class)
CLASS_COLORS = {0: "#ec4647", 1: "#257de0"}
HIST_BINS = 15
HIST_ALPHA = 0.55
# Bar chart
BAR_EDGE_COLOR = "#ffffff"
BAR_ERROR_COLOR = "#4d4d4d"
BAR_ERROR_CAPSIZE = 2
SHOW_BAR_ERRORBARS = True
