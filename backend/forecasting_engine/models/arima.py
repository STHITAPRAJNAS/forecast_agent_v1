# ARIMA Model for Time Series Forecasting
# TODO: Add implementation 
import pmdarima as pm
from pmdarima.arima import ndiffs
import pandas as pd
try:
    from backend.forecasting_engine.models.base import ForecastingModel
except ImportError:
    from forecasting_engine.models.base import ForecastingModel

class AutoARIMAForecaster(ForecastingModel):
    def __init__(self, seasonal_period: int = 1, **kwargs):
        self.seasonal_period = seasonal_period
        self.model = None
        self.auto_arima_kwargs = kwargs

    def fit(self, y: pd.Series):
        d = ndiffs(y, test='adf')
        default_kwargs = {
            'start_p': 1, 'start_q': 1, 'test': 'adf', 'max_p': 3, 'max_q': 3,
            'm': self.seasonal_period, 'd': d, 'seasonal': self.seasonal_period > 1,
            'start_P': 0, 'D': None, 'trace': False, 'error_action': 'ignore',
            'suppress_warnings': True, 'stepwise': True
        }
        final_kwargs = {**default_kwargs, **self.auto_arima_kwargs}
        self.model = pm.auto_arima(y, **final_kwargs)
        return self

    def predict(self, horizon: int, return_conf_int: bool = True, alpha: float = 0.05):
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        
        forecasts, conf_int = self.model.predict(n_periods=horizon, return_conf_int=True, alpha=alpha)
        conf_int_df = pd.DataFrame(conf_int, columns=['lower_bound', 'upper_bound'], index=forecasts.index)
        
        if return_conf_int:
            return forecasts, conf_int_df
        return forecasts

    def get_params(self):
        return self.model.get_params() if self.model else {}