# Data Preprocessor for Time Series Forecasting
# TODO: Add implementation 
import pandas as pd
import numpy as np
from typing import Literal
from scipy.stats import median_abs_deviation
from statsmodels.tsa.seasonal import STL

class TimeSeriesPreprocessor:
    def __init__(self, data: pd.DataFrame, timestamp_col: str, data_col: str):
        self.df = data.copy()
        self.timestamp_col = timestamp_col
        self.data_col = data_col
        self.decomposition = None
        self._prepare_dataframe()

    def _prepare_dataframe(self):
        if not pd.api.types.is_datetime64_any_dtype(self.df[self.timestamp_col]):
            self.df[self.timestamp_col] = pd.to_datetime(self.df[self.timestamp_col])
        self.df = self.df.set_index(self.timestamp_col).sort_index()
        self.df = self.df[[self.data_col]]
        if self.df.index.freq is None:
            self.df = self.df.asfreq(pd.infer_freq(self.df.index))

    def handle_missing_values(self, method: Literal['forward_fill', 'backward_fill', 'linear_interpolate'] = 'linear_interpolate'):
        if method == 'forward_fill': self.df[self.data_col].ffill(inplace=True)
        elif method == 'backward_fill': self.df[self.data_col].bfill(inplace=True)
        else: self.df[self.data_col].interpolate(method='linear', inplace=True)
        self.df.dropna(inplace=True)
        return self

    def handle_outliers(self, method: Literal['iqr', 'hampel'] = 'hampel', window_size: int = 10, n_sigmas: float = 3.0):
        if method == 'hampel':
            rolling_median = self.df[self.data_col].rolling(window=window_size, center=True, min_periods=1).median()
            rolling_mad = self.df[self.data_col].rolling(window=window_size, center=True, min_periods=1).apply(lambda x: median_abs_deviation(x, nan_policy='omit'))
            threshold = n_sigmas * 1.4826 * rolling_mad
            outlier_indices = np.abs(self.df[self.data_col] - rolling_median) > threshold
            self.df.loc[outlier_indices, self.data_col] = rolling_median[outlier_indices]
        else: # IQR
            Q1, Q3 = self.df[self.data_col].quantile(0.25), self.df[self.data_col].quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            self.df[self.data_col] = np.clip(self.df[self.data_col], lower, upper)
        return self

    def decompose(self, period: int = None, robust: bool = True):
        series = self.df[self.data_col]
        if period is None and series.index.freq:
            freq = pd.infer_freq(series.index)
            if freq:
                if 'D' in freq: period = 7
                elif 'M' in freq: period = 12
        if period is None or period <= 1:
            print("Warning: Could not infer seasonal period > 1. Decomposition skipped.")
            self.decomposition = pd.DataFrame(index=series.index, columns=['trend', 'seasonal', 'residual']).fillna(0)
            self.decomposition['trend'] = series # Assign series to trend if no seasonality
            return self.decomposition
        
        stl = STL(series, period=period, robust=robust)
        result = stl.fit()
        self.decomposition = pd.DataFrame({'trend': result.trend, 'seasonal': result.seasonal, 'residual': result.resid})
        return self.decomposition