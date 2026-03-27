"""
Peripheral Signal Encoders
===========================
CNN + BiLSTM encoders for non-EEG physiological signals.
"""

import torch
import torch.nn as nn


class PeripheralEncoder(nn.Module):
    """
    Encoder for peripheral physiological signals (EDA, BVP, ECG, TEMP, RESP, EMG).
    Architecture: 1D CNN blocks → BiLSTM → embedding.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 128,
        num_cnn_layers: int = 3,
        num_lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        channels = [in_channels, 32, 64, 128][:num_cnn_layers + 1]
        cnn_layers = []
        for i in range(num_cnn_layers):
            cnn_layers.extend([
                nn.Conv1d(channels[i], channels[i + 1], kernel_size=7, padding=3),
                nn.BatchNorm1d(channels[i + 1]),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=2, stride=2),
                nn.Dropout(dropout),
            ])
        self.cnn = nn.Sequential(*cnn_layers)

        self.lstm = nn.LSTM(
            input_size=channels[-1],
            hidden_size=hidden_dim // 2,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:  x: (batch, n_channels, seq_len)
        Returns: (batch, hidden_dim)
        """
        out = self.cnn(x)
        out = out.transpose(1, 2)
        _, (h_n, _) = self.lstm(out)
        hidden = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        return self.fc(hidden)
