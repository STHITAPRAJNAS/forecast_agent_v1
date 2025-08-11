# MLP Model for Time Series Forecasting
# TODO: Add implementation 
import torch.nn as nn
try:
    from backend.forecasting_engine.models.base_dl import BaseDeepLearningForecaster
except ImportError:
    from forecasting_engine.models.base_dl import BaseDeepLearningForecaster

class MLPModel(nn.Module):
    def __init__(self, lookback, horizon):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(lookback, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, horizon)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)

class MLPForecaster(BaseDeepLearningForecaster):
    def _get_model(self) -> nn.Module:
        return MLPModel(self.lookback, self.horizon)