# Model Explainer for Time Series Forecasting
# TODO: Add implementation 
import pandas as pd

def generate_explanation(decomposition: pd.DataFrame, forecast: pd.Series, best_model_params: dict) -> str:
    trend_start = decomposition['trend'].iloc
    trend_end = decomposition['trend'].iloc[-1]
    trend_change = ((trend_end - trend_start) / abs(trend_start)) * 100 if trend_start!= 0 else 0
    
    if trend_change > 5: trend_desc = f"a strong upward trend (approx. {trend_change:.1f}% growth)"
    elif trend_change < -5: trend_desc = f"a strong downward trend (approx. {trend_change:.1f}% decline)"
    else: trend_desc = "a relatively stable long-term trend"

    seasonal_amplitude = decomposition['seasonal'].max() - decomposition['seasonal'].min()
    seasonal_desc = f"a recurring seasonal pattern with a peak-to-trough variation of approx. {seasonal_amplitude:.2f} units" if seasonal_amplitude > 0.01 else "no significant seasonal pattern"

    forecast_mean = forecast.mean()
    model_name = best_model_params.get('model_type', 'Unknown')
    
    explanation = (
        f"The best model selected was **{model_name}**. The forecast is driven by two main factors: **{trend_desc}** and **{seasonal_desc}**. "
        f"Based on these patterns, the average forecasted value over the next {len(forecast)} periods is approximately **{forecast_mean:.2f}**."
    )
    return explanation