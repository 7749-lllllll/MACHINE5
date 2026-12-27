# src/dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset
from src.config import WINDOW_SIZE, SENSOR_COLS

class FD004WindowDataset(Dataset):
    def __init__(self, df, window_size=WINDOW_SIZE, is_test=False, test_rul=None):
        self.samples = []
        self.regimes = []
        self.targets = []
        self.window_size = window_size

        for uid, g in df.groupby("unit_number"):
            g = g.sort_values("cycle")
            arr = g[SENSOR_COLS].values.astype(np.float32)
            reg = int(g["regime"].iloc[-1])

            if is_test:
                if len(arr) >= window_size:
                    self.samples.append(arr[-window_size:])
                else:
                    pad = np.zeros((window_size - len(arr), len(SENSOR_COLS)), dtype=np.float32)
                    self.samples.append(np.vstack([pad, arr]))
                self.regimes.append(reg)
                self.targets.append(float(test_rul[uid - 1]) if test_rul is not None else 0.0)
            else:
                rul = g["rul"].values.astype(np.float32)
                for i in range(len(arr) - window_size + 1):
                    self.samples.append(arr[i:i + window_size])
                    self.regimes.append(reg)
                    self.targets.append(rul[i + window_size - 1])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.samples[idx], dtype=torch.float32),
            torch.tensor(self.regimes[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.float32),
        )