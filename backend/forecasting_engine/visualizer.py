# Data Visualizer for Time Series Forecasting
# TODO: Add implementation 
import matplotlib.pyplot as plt
import pandas as pd
import base64
from io import BytesIO

def plot_forecast(hist: pd.Series, forecast: pd.Series, conf_int: pd.DataFrame, decomp: pd.DataFrame) -> str:
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True, gridspec_kw={'height_ratios': [3, 1, 1, 1]})
    
    # Main forecast plot
    axes.plot(hist.index, hist.values, label='Historical Data', color='black', linewidth=1.5)
    axes.plot(forecast.index, forecast.values, label='Forecast', color='red', linestyle='--')
    if conf_int is not None and not conf_int.isnull().all().all():
        axes.fill_between(conf_int.index, conf_int['lower_bound'], conf_int['upper_bound'], color='pink', alpha=0.4, label='95% Confidence Interval')
    axes.set_title('Time Series Forecast', fontsize=16)
    axes.set_ylabel('Value')
    axes.legend()
    
    # Component plots
    axes[1].plot(decomp.index, decomp['trend'], label='Trend', color='blue')
    axes[1].set_title('Trend Component')
    axes[2].plot(decomp.index, decomp['seasonal'], label='Seasonal', color='green')
    axes[2].set_title('Seasonal Component')
    axes[3].plot(decomp.index, decomp['residual'], label='Residual', color='grey', marker='.', linestyle='none', alpha=0.6)
    axes[3].set_title('Residual Component')
    axes[3].set_xlabel('Date')

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return image_base64