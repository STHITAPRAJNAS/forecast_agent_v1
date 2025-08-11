# Mamba Model for Time Series Forecasting
# TODO: Add implementation 
import torch.nn as nn
try:
    from backend.forecasting_engine.models.base_dl import BaseDeepLearningForecaster
except ImportError:
    from forecasting_engine.models.base_dl import BaseDeepLearningForecaster

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None

class MambaModel(nn.Module):
    def __init__(self, lookback, horizon, d_model=64, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if Mamba is None:
            raise ImportError("Mamba model requires 'mamba-ssm' and 'causal-conv1d'. Please install them.")
        self.input_embedding = nn.Linear(1, d_model)
        self.mamba_layer = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.decoder = nn.Linear(d_model * lookback, horizon)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_embedding(x)
        x = self.mamba_layer(x)
        x = x.reshape(x.size(0), -1)
        return self.decoder(x)

class MambaForecaster(BaseDeepLearningForecaster):
    def _get_model(self) -> nn.Module:
        return MambaModel(self.lookback, self.horizon)