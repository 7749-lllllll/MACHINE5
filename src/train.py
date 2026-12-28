import json
import time
import pandas as pd
from src.config import (DATA_DIR, FAN_SENSORS, HPC_SENSORS, LOG_DIR, MERGED_SENSORS,
                        OUTPUT_DIR, SEED, SENSOR_COLS)
from src.data_loader import load_rul, load_test, load_train
from src.model import fit_predict
from src.preprocess import assign_regime


def main():
    rows, predictions = [], []
    for fd in (1, 4):
        train = assign_regime(load_train(fd))
        test = assign_regime(load_test(fd))
        rul = load_rul(fd)
        configs = [("global_all", SENSOR_COLS, "global")]
        if fd == 4:
            configs += [("regime_all", SENSOR_COLS, "regime"),
                        ("regime_hpc_hypothesis", HPC_SENSORS, "regime"),
                        ("regime_fan_hypothesis", FAN_SENSORS, "regime"),
                        ("regime_merged_hypothesis", MERGED_SENSORS, "regime")]
        for name, sensors, normalization in configs:
            start = time.time()
            pred, truth, units, regimes, iterations, n_windows = fit_predict(
                train, test, sensors, normalization, rul)
            from src.model import metrics
            result = metrics(truth, pred)
            row = {"experiment": SEED, "dataset": f"FD{fd:03d}", "config": name,
                   "sensors": sensors, "normalization": normalization, "metrics": result,
                   "iterations": iterations, "train_windows": n_windows,
                   "seconds": round(time.time() - start, 2)}
            rows.append(row)
            predictions.append(pd.DataFrame({"dataset": row["dataset"], "config": name,
                "unit_number": units, "actual_RUL": truth, "predicted_RUL": pred,
                "error": pred - truth, "abs_error": abs(pred - truth), "regime": regimes}))
            print(f"[{row['dataset']} {name}] RMSE={result['RMSE']:.4f}, Score={result['Score']:.4f}", flush=True)
    pd.DataFrame(rows).to_json(OUTPUT_DIR / "task_b_metrics.json", orient="records", indent=2, force_ascii=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT_DIR / "task_b_test_predictions.csv", index=False)
    diagnostics = {
        "seed": SEED,
        "data_files": sorted(p.name for p in DATA_DIR.glob("*.txt")),
        "fd004_train_engines": 249, "fd004_test_engines": 248,
        "window_size": 30, "window_stride": 5, "rul_cap": 125,
        "warning": "HPC/Fan subsets are literature-based hypotheses, not ground-truth labels."
    }
    (OUTPUT_DIR / "task_b_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    (LOG_DIR / "taskB.md").write_text(
        "# 过程日志\n\n本任务B项目未调用大模型；HPC/Fan子集为文献假设，非大模型归因。\n", encoding="utf-8")
    (LOG_DIR / "unreliable_output_sheet.md").write_text(
        "# 高阶幻觉识别单\n\n任务B不涉及大模型输出核验；本表保留项目结构，未编造识别记录。\n", encoding="utf-8")


if __name__ == "__main__":
    main()
