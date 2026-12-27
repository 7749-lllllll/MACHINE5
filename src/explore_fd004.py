# src/explore_fd004.py
import pandas as pd
from src.config import OUTPUT_DIR, CANDIDATE_DROP
from src.data_loader import load_train

def main():
    df = load_train()
    sensors = [f"s_{i}" for i in range(1, 22)]
    ops = ["op_1", "op_2", "op_3"]

    stats = df[sensors].agg(["mean", "std", "var", "min", "max"]).T
    stats["dropped"] = stats.index.isin(CANDIDATE_DROP)
    stats.to_csv(OUTPUT_DIR / "fd004_sensor_stats.csv")
    print("saved fd004_sensor_stats.csv")

    # 工况统计：对 op_1/2/3 做聚类分箱观察 6 种工况
    regime_summary = df[ops].describe()
    regime_summary.to_csv(OUTPUT_DIR / "fd004_regime_stats.csv")
    print("saved fd004_regime_stats.csv")

    # 按发动机统计运行长度分布，辅助说明工况切换
    length = df.groupby("unit_number")["cycle"].max()
    print(f"Engine count: {len(length)}, mean length: {length.mean():.1f}, max: {length.max()}")

if __name__ == "__main__":
    main()