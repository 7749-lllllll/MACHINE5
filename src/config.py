# src/config.py
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

COLUMNS = (
    ["unit_number", "cycle"]
    + [f"op_{i}" for i in range(1, 4)]
    + [f"s_{i}" for i in range(1, 22)]
)

# FD004 中恒定/低方差传感器需重新统计验证
CANDIDATE_DROP = ["s_1", "s_5", "s_10", "s_16", "s_18", "s_19"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22) if f"s_{i}" not in CANDIDATE_DROP]

WINDOW_SIZE = 30
RUL_CAP = 125

BATCH_SIZE = 64
EPOCHS = 35
PATIENCE = 8
LR = 1e-3
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"