import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from src.config import (HPC_SENSORS, FAN_SENSORS, L2_REGULARIZATION, LEARNING_RATE,
                        MAX_ITER, MAX_LEAF_NODES, MIN_SAMPLES_LEAF, SEED)


def nasa_score(y_true, y_pred):
    delta = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.mean(np.where(delta < 0, np.exp(-delta / 10) - 1, np.exp(delta / 13) - 1)))


def metrics(y_true, y_pred):
    error = np.asarray(y_pred) - np.asarray(y_true)
    return {"RMSE": float(np.sqrt(np.mean(error ** 2))),
            "Score": nasa_score(y_true, y_pred),
            "MAE": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error))}


def fit_predict(train, test, sensor_cols, normalization, rul):
    from src.preprocess import build_windows
    X, y, units, _ = build_windows(train, sensor_cols, normalization)
    Xt, yt, test_units, test_regimes = build_windows(test, sensor_cols, normalization, True, rul)
    model = HistGradientBoostingRegressor(
        max_iter=MAX_ITER, learning_rate=LEARNING_RATE, max_leaf_nodes=MAX_LEAF_NODES,
        min_samples_leaf=MIN_SAMPLES_LEAF, l2_regularization=L2_REGULARIZATION,
        early_stopping=True, validation_fraction=.12, n_iter_no_change=25, random_state=SEED)
    model.fit(X, y)
    prediction = np.maximum(0, model.predict(Xt))
    return prediction, yt, test_units, test_regimes, model.n_iter_, len(X)
