# Transformer Model for Time Series Forecasting
# TODO: Add implementation 
import torch
import torch.nn as nn
import math
try:
    from backend.forecasting_engine.models.base_dl import BaseDeepLearningForecaster
except ImportError:
    from forecasting_engine.models.base_dl import BaseDeepLearningForecaster

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerModel(nn.Module):
    def __init__(self, lookback, horizon, d_model=64, nhead=4, num_encoder_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_embedding = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        self.decoder = nn.Linear(d_model * lookback, horizon)
        self.d_model = d_model

    def forward(self, src):
        src = src.unsqueeze(-1)
        src = self.input_embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = output.reshape(output.size(0), -1)
        return self.decoder(output)

class TransformerForecaster(BaseDeepLearningForecaster):
    def _get_model(self) -> nn.Module:
        return TransformerModel(self.lookback, self.horizon)