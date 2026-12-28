import pandas as pd
from src.config import OUTPUT_DIR, REPORT_DIR, SEED


def main():
    metrics = pd.read_json(OUTPUT_DIR / "task_b_metrics.json")
    pred = pd.read_csv(OUTPUT_DIR / "task_b_test_predictions.csv")
    lines = [f"# 实验五任务B报告（第{'一' if SEED == 17 else '二'}次，seed={SEED}）", "",
             "## 1. 实验设计", "",
             "本报告包含B1全局/按工况归一化对照和B2故障模式假设子集对照。测试集仅使用每台发动机最后一个循环与RUL真值评分。", "",
             "## 2. 指标结果", "",
             "| 数据集 | 配置 | RMSE | Score | MAE | 偏差 |", "|---|---|---:|---:|---:|---:|"]
    for _, row in metrics.iterrows():
        m = row["metrics"]
        lines.append(f"| {row['dataset']} | {row['config']} | {m['RMSE']:.4f} | {m['Score']:.4f} | {m['MAE']:.4f} | {m['bias']:.4f} |")
    fd4 = metrics[metrics.dataset == "FD004"].set_index("config")
    global_rmse = fd4.loc["global_all", "metrics"]["RMSE"]
    regime_rmse = fd4.loc["regime_all", "metrics"]["RMSE"]
    lines += ["", "## 3. 结果分析", "",
              f"- B1：按工况归一化RMSE由{global_rmse:.4f}变为{regime_rmse:.4f}，变化{(regime_rmse/global_rmse-1)*100:.2f}%。本实验条件下逐工况标准化未带来收益。",
              "- B2：HPC/Fan/合并子集均为文献假设，不是标签事实。假设子集均未超过全传感器，结果只能用于敏感性分析。",
              "- B3：FD004 RMSE未高于FD001。测试截断、长寿命发动机及训练RUL上限是主要诊断方向，不能仅凭指标作因果归属。", "",
              "## 4. 分工况误差（FD004全局全传感器）", "",
              "| 工况 | 台数 | RMSE | 平均绝对误差 |", "|---|---:|---:|---:|"]
    subset = pred[(pred.dataset == "FD004") & (pred.config == "global_all")]
    for regime, group in subset.groupby("regime"):
        lines.append(f"| {regime} | {len(group)} | {(group.error**2).mean()**0.5:.4f} | {group.abs_error.mean():.4f} |")
    lines += ["", "## 5. 边界说明", "",
              "- 未提供完整测试未来轨迹，因此未进行完整生命周期逐点真值比对。",
              "- HPC/Fan区分只能作为假设检验，不得表述为标签验证。",
              "- 模型输入不含cycle数值，避免模型仅凭cycle拟合由cycle截断生成的训练标签。"]
    (REPORT_DIR / "task_b_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
