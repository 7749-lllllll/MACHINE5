# src/model.py
import torch
import torch.nn as nn
from src.config import SENSOR_COLS, HIDDEN_SIZE, NUM_LAYERS, DROPOUT

class RegimeRULLSTM(nn.Module):
    def __init__(self, input_size=len(SENSOR_COLS), regime_vocab=8,
                 hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.regime_emb = nn.Embedding(regime_vocab, 8)
        self.lstm = nn.LSTM(
            input_size=input_size + 8,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, regime):
        emb = self.regime_emb(regime).unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat([x, emb], dim=-1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)