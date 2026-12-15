"""Model definitions: preprocessing (manuscript Table-1) + estimator, as sklearn Pipelines."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC

import config as cfg
from copdpr.data import categorical_columns, numeric_columns


def _to_int(X):
    """Imputed categorical codes -> int (CatBoost requires int/str categories)."""
    return X.astype(int)


def build_preprocessor(scale, onehot, pandas_out=False):
    num_steps = [("impute", SimpleImputer(strategy=cfg.NUMERIC_IMPUTE_STRATEGY))]
    if scale:
        num_steps.append(("minmax", MinMaxScaler()))

    cat_steps = [("impute", SimpleImputer(strategy=cfg.CATEGORICAL_IMPUTE_STRATEGY))]
    if onehot:
        cat_steps.append(("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                                  sparse_output=False)))
    else:
        cat_steps.append(("to_int", FunctionTransformer(_to_int, feature_names_out="one-to-one")))

    ct = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric_columns()),
         ("cat", Pipeline(cat_steps), categorical_columns())],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if pandas_out:
        ct.set_output(transform="pandas")
    return ct


def _nn_estimator():
    if cfg.NN_BACKEND == "keras":
        from copdpr.keras_model import KerasMLPClassifier
        return KerasMLPClassifier(random_state=cfg.RANDOM_STATE, **cfg.NN_FIXED_PARAMS)
    return MLPClassifier(max_iter=2000, early_stopping=True, alpha=cfg.NN_FIXED_PARAMS["l2"],
                         batch_size=cfg.NN_FIXED_PARAMS["batch_size"], random_state=cfg.RANDOM_STATE)


def build_estimator(key):
    rs = cfg.RANDOM_STATE
    if key == "lr":
        return LogisticRegression(solver="liblinear", max_iter=5000, random_state=rs)
    if key == "nb":
        return GaussianNB()
    if key == "svm":
        return SVC(probability=True, random_state=rs)
    if key == "rf":
        return RandomForestClassifier(random_state=rs, n_jobs=1)
    if key == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=rs, verbose=0, thread_count=1,
                                  allow_writing_files=False, cat_features=categorical_columns())
    if key == "nn":
        return _nn_estimator()
    raise KeyError(f"Unknown model key: {key}")


def param_grid(key):
    grid = dict(cfg.MODELS[key]["grid"])
    if key == "nn" and cfg.NN_BACKEND != "keras":   # translate to MLPClassifier names
        rename = {"hidden_layers": "hidden_layer_sizes", "learning_rate": "learning_rate_init"}
        grid = {rename.get(k, k): v for k, v in grid.items() if k != "dropout"}
    return {f"clf__{k}": v for k, v in grid.items()}


def build_pipeline(key):
    m = cfg.MODELS[key]
    pre = build_preprocessor(m["scale"], m["onehot"], pandas_out=(key == "catboost"))
    return Pipeline([("prep", pre), ("clf", build_estimator(key))])


def enabled_models():
    return [k for k, m in cfg.MODELS.items() if m["enabled"]]


def model_name(key):
    return cfg.MODELS[key]["name"]


def transformed_feature_names(fitted_pipeline):
    return np.asarray(fitted_pipeline[:-1].get_feature_names_out())
