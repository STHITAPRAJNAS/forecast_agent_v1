# Base Deep Learning Model Class for Time Series Forecasting
# TODO: Add implementation 
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
try:
    from backend.forecasting_engine.models.base import ForecastingModel
except ImportError:
    from forecasting_engine.models.base import ForecastingModel
from tqdm import trange

class TimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(self, data, lookback, horizon):
        self.data = data
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self):
        return len(self.data) - self.lookback - self.horizon + 1

    def __getitem__(self, i):
        x = self.data[i:i+self.lookback]
        y = self.data[i+self.lookback:i+self.lookback+self.horizon]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

class BaseDeepLearningForecaster(ForecastingModel):
    def __init__(self, lookback: int, horizon: int, epochs: int = 100, batch_size: int = 32, lr: float = 0.001):
        self.lookback = lookback
        self.horizon = horizon
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model = None
        self.scaler_mean = None
        self.scaler_std = None
        self.last_known_data = None

    def _get_model(self) -> nn.Module:
        raise NotImplementedError

    def fit(self, y: pd.Series):
        self.last_known_data = y.copy()
        self.model = self._get_model()
        
        self.scaler_mean = y.mean()
        self.scaler_std = y.std()
        y_scaled = (y.values - self.scaler_mean) / self.scaler_std
        
        dataset = TimeSeriesDataset(y_scaled, self.lookback, self.horizon)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        
        self.model.train()
        pbar = trange(self.epochs, desc=f"Training {self.__class__.__name__}")
        for _ in pbar:
            for x_batch, y_batch in dataloader:
                optimizer.zero_grad()
                output = self.model(x_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, horizon: int, return_conf_int: bool = False, **kwargs):
        if self.model is None or self.scaler_mean is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        self.model.eval()
        with torch.no_grad():
            last_window = self.last_known_data.values[-self.lookback:]
            last_window_scaled = (last_window - self.scaler_mean) / self.scaler_std
            
            predictions_scaled = []
            current_input = torch.tensor(last_window_scaled, dtype=torch.float32).unsqueeze(0)

            for _ in range(int(np.ceil(horizon / self.horizon))):
                pred = self.model(current_input)
                predictions_scaled.extend(pred.squeeze().tolist())
                new_input_part = pred[:, :self.lookback - self.horizon] if self.horizon < self.lookback else pred
                current_input = torch.cat((current_input[:, self.horizon:], new_input_part), dim=1)

            predictions_scaled = np.array(predictions_scaled[:horizon])
            predictions = (predictions_scaled * self.scaler_std) + self.scaler_mean
            
            future_index = pd.date_range(start=self.last_known_data.index[-1] + self.last_known_data.index.freq, periods=horizon, freq=self.last_known_data.index.freq)
            forecasts = pd.Series(predictions, index=future_index)

            if return_conf_int:
                conf_int_df = pd.DataFrame({'lower_bound': np.nan, 'upper_bound': np.nan}, index=forecasts.index)
                return forecasts, conf_int_df
            return forecasts