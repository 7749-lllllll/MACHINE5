from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
LOG_DIR = ROOT / "logs"
for directory in (OUTPUT_DIR, REPORT_DIR, LOG_DIR):
    directory.mkdir(exist_ok=True)

COLUMNS = ["unit_number", "cycle"] + [f"op_{i}" for i in range(1, 4)] + [f"s_{i}" for i in range(1, 22)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
HPC_SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_11", "s_12", "s_15", "s_17", "s_20", "s_21"]
FAN_SENSORS = ["s_8", "s_9", "s_13", "s_14"]
MERGED_SENSORS = sorted(set(HPC_SENSORS + FAN_SENSORS), key=lambda x: int(x.split("_")[1]))
WINDOW_SIZE = 30
WINDOW_STRIDE = 5
RUL_CAP = 125
SEED = 17
MAX_ITER = 220
LEARNING_RATE = 0.06
MAX_LEAF_NODES = 23
MIN_SAMPLES_LEAF = 25
L2_REGULARIZATION = 1.0
