# src/evaluate.py
import numpy as np
import pandas as pd
from datetime import datetime
from src.config import OUTPUT_DIR
from src.data_loader import load_rul
from src.preprocess import assign_regime
from src.data_loader import load_test

def nasa_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(sum(np.exp(-e / 13.0) - 1 if e < 0 else np.exp(e / 10.0) - 1 for e in d))

def main():
    y_true = load_rul()["rul"].values.astype(float)
    pred_df = pd.read_csv(OUTPUT_DIR / "blind_prediction.csv")
    y_pred = pred_df["predicted_RUL"].values.astype(float)

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    score = nasa_score(y_true, y_pred)

    test_df = assign_regime(load_test())
    last_regime = test_df.groupby("unit_number")["regime"].last().reindex(range(1, len(y_true) + 1)).values

    pred_df["actual_RUL"] = y_true
    pred_df["error"] = pred_df["predicted_RUL"] - pred_df["actual_RUL"]
    pred_df["abs_error"] = np.abs(pred_df["error"])
    pred_df["regime"] = last_regime

    print(f"[Evaluate FD004] RMSE={rmse:.2f}, Score={score:.2f}")
    by_reg = pred_df.groupby("regime").agg(
        count=("unit_number", "count"),
        rmse=("error", lambda e: float(np.sqrt(np.mean(e ** 2)))),
        score=("abs_error", "mean")
    )
    print(by_reg)

    lines = [
        "# FD004 后验纠偏与工况分析",
        f"\n生成时间：{datetime.now().isoformat()}",
        f"\n- RMSE：**{rmse:.2f}**",
        f"- NASA Score：**{score:.2f}**",
        "\n## 分工况表现",
        "| regime | 台数 | RMSE | 平均绝对误差 |",
        "|---|---|---|---|",
    ]
    for r, row in by_reg.iterrows():
        lines.append(f"| {r} | {int(row['count'])} | {row['rmse']:.2f} | {row['score']:.2f} |")

    large = pred_df[pred_df["abs_error"] >= 25].sort_values("abs_error", ascending=False)
    lines += ["\n## 大误差样本（|误差|>=25）", "| unit | pred | actual | error | conf | regime |",
              "|---|---|---|---|---|---|"]
    for _, r in large.iterrows():
        lines.append(f"| {int(r['unit_number'])} | {r['predicted_RUL']:.1f} | {r['actual_RUL']:.0f} | {r['error']:+.1f} | {r['confidence']} | {int(r['regime'])} |")

    (OUTPUT_DIR / "post_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Evaluate] saved post_analysis.md")

if __name__ == "__main__":
    main()