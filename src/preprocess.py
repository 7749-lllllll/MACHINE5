import numpy as np
from src.config import RUL_CAP, WINDOW_SIZE, WINDOW_STRIDE


def assign_regime(df):
    """Map noisy operating settings to the nearest documented six-condition centroid."""
    centers = np.array([[0, 0, 100], [42, .84, 100], [10, .25, 100],
                        [20, .7, 100], [25, .62, 100], [35, .84, 100]], dtype=float)
    obs = df[["op_1", "op_2", "op_3"]].to_numpy(dtype=float, copy=True)
    obs[:, 0] /= 10
    centers[:, 0] /= 10
    out = df.copy()
    out["regime"] = ((obs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return out


def build_windows(df, sensor_cols, normalization, is_test=False, rul=None):
    """Build per-engine trailing windows; test uses only the final observed cycle."""
    X, y, units, regimes = [], [], [], []
    for unit, group in df.groupby("unit_number", sort=True):
        group = group.sort_values("cycle")
        raw = group[sensor_cols].to_numpy(dtype=float)
        if normalization == "global":
            mu = df[sensor_cols].mean().to_numpy()
            sd = df[sensor_cols].std().to_numpy().clip(1e-8)
            z = (raw - mu) / sd
        elif normalization == "regime":
            z = np.empty_like(raw)
            for regime in range(6):
                mask = group["regime"].to_numpy() == regime
                ref = df[df["regime"] == regime]
                mu = ref[sensor_cols].mean().to_numpy()
                sd = ref[sensor_cols].std().to_numpy().clip(1e-8)
                z[mask] = (raw[mask] - mu) / sd
        else:
            raise ValueError(f"Unknown normalization: {normalization}")
        ends = [len(group)] if is_test else range(WINDOW_SIZE, len(group) + 1, WINDOW_STRIDE)
        for end in ends:
            window = z[max(0, end - WINDOW_SIZE):end]
            if len(window) < WINDOW_SIZE:
                window = np.vstack([np.repeat(window[:1], WINDOW_SIZE - len(window), axis=0), window])
            X.append(window.ravel())
            y.append(int(rul[unit - 1]) if is_test else max(RUL_CAP - int(group["cycle"].iloc[end - 1]), 0))
            units.append(unit)
            regimes.append(int(group["regime"].iloc[end - 1]))
    return np.asarray(X), np.asarray(y), np.asarray(units), np.asarray(regimes)
