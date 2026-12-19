"""PyTorch LSTM architecture, kept in its own light module so the serving image
can unpickle MLflow PyTorch models without importing the training pipeline."""

import torch
import torch.nn as nn

from src.features import MIN_LAG as HORIZON  # noqa: E402

SEQ_LEN = 28


class DemandLSTM(nn.Module):
    """2-layer LSTM: (batch, seq_len, 1) log1p demand -> (batch, horizon) log1p demand."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = HORIZON,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
