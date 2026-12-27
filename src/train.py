# src/train.py
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from src.config import BATCH_SIZE, EPOCHS, PATIENCE, LR, DEVICE, OUTPUT_DIR, SEED
from src.data_loader import load_train
from src.preprocess import (
    add_train_rul, assign_regime, fit_scaler_by_regime,
    save_scaler, apply_scaler_by_regime
)
from src.dataset import FD004WindowDataset
from src.model import RegimeRULLSTM

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed()
    df = assign_regime(add_train_rul(load_train()))

    ids = df["unit_number"].unique()
    train_ids, val_ids = train_test_split(ids, test_size=0.15, random_state=SEED)
    tr = df[df["unit_number"].isin(train_ids)]
    va = df[df["unit_number"].isin(val_ids)]

    stats = fit_scaler_by_regime(tr)
    save_scaler(stats)

    tr = apply_scaler_by_regime(tr, stats)
    va = apply_scaler_by_regime(va, stats)

    train_ds = FD004WindowDataset(tr)
    val_ds = FD004WindowDataset(va)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = RegimeRULLSTM().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val = float("inf"); no_improve = 0
    best_path = OUTPUT_DIR / "model_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train(); train_loss = 0.0
        for xb, rb, yb in train_loader:
            xb, rb, yb = xb.to(DEVICE), rb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb, rb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)

        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for xb, rb, yb in val_loader:
                xb, rb, yb = xb.to(DEVICE), rb.to(DEVICE), yb.to(DEVICE)
                val_loss += criterion(model(xb, rb), yb).item() * len(xb)

        tr_rmse = (train_loss / len(train_ds)) ** 0.5
        va_rmse = (val_loss / len(val_ds)) ** 0.5
        tag = ""
        if va_rmse < best_val:
            best_val = va_rmse; no_improve = 0
            torch.save(model.state_dict(), best_path); tag = " *saved*"
        else:
            no_improve += 1

        print(f"Epoch {epoch:03d} | train RMSE {tr_rmse:6.2f} | val RMSE {va_rmse:6.2f}{tag}")
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"[Done] Best val RMSE {best_val:.2f} -> {best_path}")

if __name__ == "__main__":
    main()