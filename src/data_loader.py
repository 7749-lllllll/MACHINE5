# src/data_loader.py
import pandas as pd
from src.config import DATA_DIR, COLUMNS

def load_train():
    return pd.read_csv(DATA_DIR / "train_FD004.txt", sep=r"\s+", header=None, names=COLUMNS)

def load_test():
    return pd.read_csv(DATA_DIR / "test_FD004.txt", sep=r"\s+", header=None, names=COLUMNS)

def load_rul():
    """仅在 evaluate 阶段调用。predict 阶段严禁调用。"""
    return pd.read_csv(DATA_DIR / "RUL_FD004.txt", sep=r"\s+", header=None, names=["rul"])