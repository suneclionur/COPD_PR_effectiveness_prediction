"""A small scikit-learn compatible wrapper around a Keras feed-forward network.

Being a proper sklearn estimator lets the network go through exactly the same
Pipeline / GridSearchCV / permutation-importance code as every other model.
Keras models cannot be pickled in TF 2.10, so the fitted network is stored as
(architecture JSON, weights) and rebuilt on unpickling.
"""
import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _tf():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # older TF
        pass
    return tf


class KerasMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layers=(32,), dropout=0.0, l2=1e-3, learning_rate=1e-3,
                 epochs=300, batch_size=32, early_stopping=True, patience=25,
                 validation_split=0.15, activation="relu", random_state=42, verbose=0):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.l2 = l2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_split = validation_split
        self.activation = activation
        self.random_state = random_state
        self.verbose = verbose

    def _build(self, n_features):
        tf = _tf()
        reg = tf.keras.regularizers.l2(self.l2) if self.l2 else None
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(n_features,)))
        for units in self.hidden_layers:
            model.add(tf.keras.layers.Dense(units, activation=self.activation, kernel_regularizer=reg))
            if self.dropout:
                model.add(tf.keras.layers.Dropout(self.dropout))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
                      loss="binary_crossentropy")
        return model

    def fit(self, X, y):
        tf = _tf()
        tf.keras.utils.set_random_seed(self.random_state)
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y).astype("float32").ravel()
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.model_ = self._build(X.shape[1])

        callbacks, val_split = [], 0.0
        if self.early_stopping and self.validation_split:
            val_split = self.validation_split
            # Keras takes the *last* rows for validation -> shuffle once (seeded)
            idx = np.random.RandomState(self.random_state).permutation(len(y))
            X, y = X[idx], y[idx]
            callbacks.append(tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience, restore_best_weights=True))
        hist = self.model_.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,
                               validation_split=val_split, callbacks=callbacks,
                               shuffle=True, verbose=self.verbose)
        self.history_ = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float32")
        p = self.model_(X, training=False).numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # --- pickling support ---------------------------------------------------------
    def __getstate__(self):
        state = self.__dict__.copy()
        model = state.pop("model_", None)
        if model is not None:
            state["_keras_json"] = model.to_json()
            state["_keras_weights"] = model.get_weights()
        return state

    def __setstate__(self, state):
        json_cfg = state.pop("_keras_json", None)
        weights = state.pop("_keras_weights", None)
        self.__dict__.update(state)
        if json_cfg is not None:
            tf = _tf()
            self.model_ = tf.keras.models.model_from_json(json_cfg)
            self.model_.set_weights(weights)
