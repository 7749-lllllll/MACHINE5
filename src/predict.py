# src/predict.py
import hashlib
import json
import torch
import pandas as pd
from datetime import datetime
from src.config import DEVICE, OUTPUT_DIR, WINDOW_SIZE
from src.data_loader import load_train, load_test
from src.preprocess import (
    assign_regime, fit_scaler_by_regime, save_scaler,
    load_scaler, apply_scaler_by_regime
)
from src.dataset import FD004WindowDataset
from src.model import RegimeRULLSTM

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    # 严禁调用 load_rul()
    train_df = assign_regime(load_train())
    test_df = assign_regime(load_test())

    try:
        stats = load_scaler()
        print("[Predict] Loaded scaler_stats.json")
    except FileNotFoundError:
        stats = fit_scaler_by_regime(train_df)
        save_scaler(stats)
        print("[Predict] Fitted scaler on train_df")

    test_scaled = apply_scaler_by_regime(test_df, stats)
    test_ds = FD004WindowDataset(test_scaled, window_size=WINDOW_SIZE, is_test=True, test_rul=None)

    model = RegimeRULLSTM().to(DEVICE)
    model.load_state_dict(torch.load(OUTPUT_DIR / "model_best.pt", map_location=DEVICE))
    model.eval()

    preds = []
    with torch.no_grad():
        for x, r, _ in test_ds:
            x = x.unsqueeze(0).to(DEVICE)
            r = r.unsqueeze(0).to(DEVICE)
            p = float(model(x, r).item())
            preds.append(max(0.0, p))

    now = datetime.now().isoformat()
    rows = []
    for i, p in enumerate(preds, start=1):
        conf = "high" if p < 30 or p > 100 else "medium"
        rows.append({
            "unit_number": i,
            "predicted_RUL": round(p, 2),
            "confidence": conf,
            "reason": "Regime-aware LSTM FD004, 30-cycle window",
            "model_version": "v1-fd004-regime-lstm",
            "timestamp": now,
        })

    out = pd.DataFrame(rows)
    out_path = OUTPUT_DIR / "blind_prediction.csv"
    out.to_csv(out_path, index=False)

    record = {
        "file": str(out_path),
        "generated_at": now,
        "sha256": sha256_file(out_path),
        "note": "Generated BEFORE viewing RUL_FD004.txt"
    }
    with open(OUTPUT_DIR / "blind_commit_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    print(f"[Blind] {out_path}")
    print(f"[Blind] SHA256: {record['sha256']}")

if __name__ == "__main__":
    main()