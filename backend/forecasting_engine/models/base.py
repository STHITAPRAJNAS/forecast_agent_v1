# Base Model Class for Time Series Forecasting
# TODO: Add implementation 
from abc import ABC, abstractmethod
import pandas as pd

class ForecastingModel(ABC):
    """Abstract base class for all forecasting models."""

    @abstractmethod
    def fit(self, y: pd.Series):
        """Fits the model to the time series data."""
        pass

    @abstractmethod
    def predict(self, horizon: int, return_conf_int: bool = False, **kwargs):
        """Makes future predictions."""
        pass

    def get_params(self):
        """Returns the parameters of the fitted model."""
        return self.__dict__