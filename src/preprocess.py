# src/preprocess.py
import json
import pandas as pd
from src.config import SENSOR_COLS, RUL_CAP, OUTPUT_DIR

def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    max_c = df.groupby("unit_number")["cycle"].max().rename("max_cycle")
    df = df.join(max_c, on="unit_number")
    df["rul"] = (df["max_cycle"] - df["cycle"]).clip(upper=RUL_CAP)
    df.drop(columns="max_cycle", inplace=True)
    return df

def assign_regime(df: pd.DataFrame) -> pd.DataFrame:
    """依据操作条件离散化近似 6 个工况（FD004 标准 6 工况）。"""
    df = df.copy()
    df["regime"] = (
        (df["op_1"] > df["op_1"].median()).astype(int) * 4
        + (df["op_2"] > df["op_2"].median()).astype(int) * 2
        + (df["op_3"] > df["op_3"].median()).astype(int)
    )
    return df

def fit_scaler_by_regime(train_df: pd.DataFrame) -> dict:
    """按工况分别 fit 归一化参数，避免不同工况量纲混用。"""
    stats = {}
    for r in sorted(train_df["regime"].unique()):
        sub = train_df[train_df["regime"] == r]
        stats[str(r)] = {}
        for col in SENSOR_COLS:
            lo = float(sub[col].min())
            hi = float(sub[col].max())
            stats[str(r)][col] = {"min": lo, "max": hi}
    return stats

def save_scaler(stats: dict):
    with open(OUTPUT_DIR / "scaler_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

def load_scaler() -> dict:
    with open(OUTPUT_DIR / "scaler_stats.json", "r", encoding="utf-8") as f:
        return json.load(f)

def apply_scaler_by_regime(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for r, sub_idx in df.groupby("regime").groups.items():
        r_key = str(r)
        for col in SENSOR_COLS:
            lo = stats[r_key][col]["min"]
            hi = stats[r_key][col]["max"]
            if hi - lo < 1e-8:
                df.loc[sub_idx, col] = 0.0
            else:
                df.loc[sub_idx, col] = (df.loc[sub_idx, col] - lo) / (hi - lo)
    return df