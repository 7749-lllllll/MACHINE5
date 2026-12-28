import pandas as pd
from src.config import COLUMNS, DATA_DIR


def _load(name):
    return pd.read_csv(DATA_DIR / name, sep=r"\s+", header=None, names=COLUMNS)


def load_train(fd=4):
    return _load(f"train_FD{fd:03d}.txt")


def load_test(fd=4):
    return _load(f"test_FD{fd:03d}.txt")


def load_rul(fd=4):
    return pd.read_csv(DATA_DIR / f"RUL_FD{fd:03d}.txt", sep=r"\s+", header=None, names=["rul"])["rul"].to_numpy(dtype=int)
