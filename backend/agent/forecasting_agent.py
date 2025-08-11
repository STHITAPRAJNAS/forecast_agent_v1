"""
Truly Agentic Forecasting Agent using Gemini API
A system that demonstrates true agentic behavior with reasoning, planning, and autonomous decision-making
"""

import json
import logging
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import base64
from io import BytesIO
import os

# Google Gemini API
import google.generativeai as genai

# Local imports
try:
    from backend.forecasting_engine.preprocessor import TimeSeriesPreprocessor
    from backend.forecasting_engine.selector import GeneticModelSelector
    from backend.forecasting_engine.explainer import generate_explanation
    from backend.forecasting_engine.visualizer import plot_forecast
    from backend.forecasting_engine.models.arima import AutoARIMAForecaster
    from backend.forecasting_engine.models.mlp import MLPForecaster
    from backend.forecasting_engine.models.transformer import TransformerForecaster
    from backend.forecasting_engine.models.mamba import MambaForecaster
except ImportError:
    from forecasting_engine.preprocessor import TimeSeriesPreprocessor
    from forecasting_engine.selector import GeneticModelSelector
    from forecasting_engine.explainer import generate_explanation
    from forecasting_engine.visualizer import plot_forecast
    from forecasting_engine.models.arima import AutoARIMAForecaster
    from forecasting_engine.models.mlp import MLPForecaster
    from forecasting_engine.models.transformer import TransformerForecaster
    from forecasting_engine.models.mamba import MambaForecaster

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AgenticForecastingAgent:
    """
    A truly agentic forecasting agent that demonstrates autonomous reasoning,
    planning, and decision-making capabilities using Gemini API.
    """
    
    def __init__(self, api_key: str):
        """Initialize the agentic forecasting agent"""
        self.api_key = api_key
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        self.conversation_history = []
        self.current_context = {}
        self.available_tools = {
            'analyze_data': self._analyze_time_series_data,
            'forecast': self._run_genetic_forecast,
            'compare_models': self._compare_forecasting_models,
            'generate_scenarios': self._generate_forecast_scenarios,
            'detect_anomalies': self._detect_anomalies_and_patterns,
            'plan_analysis': self._plan_analysis_strategy,
            'evaluate_results': self._evaluate_forecast_quality,
            'suggest_improvements': self._suggest_model_improvements
        }
        
    def _plan_analysis_strategy(self, user_query: str, data_summary: Dict) -> Dict:
        """
        Agentic planning: Analyze the user's request and data to create a strategic plan
        """
        planning_prompt = f"""
        As an intelligent forecasting agent, analyze this request and data to create a strategic plan:
        
        USER REQUEST: {user_query}
        DATA SUMMARY: {data_summary}
        
        Create a detailed plan that includes:
        1. What analysis steps are needed
        2. Which tools to use and in what order
        3. What insights to look for
        4. How to present results effectively
        
        Think step-by-step and be strategic about the approach.
        """
        
        response = self.model.generate_content(planning_prompt)
        return {
            "plan": response.text,
            "reasoning": "Strategic analysis plan created based on user needs and data characteristics"
        }
    
    def _analyze_time_series_data(self, time_series_data_json: str, timestamp_col: str, data_col: str) -> Dict:
        """Agentic data analysis with intelligent insights"""
        try:
            df = pd.read_json(time_series_data_json, orient='split')
            
            # Basic preprocessing
            preprocessor = TimeSeriesPreprocessor(df, timestamp_col, data_col)
            preprocessor.handle_missing_values().handle_outliers()
            decomposition = preprocessor.decompose()
            series = preprocessor.df[data_col]
            
            # Statistical analysis
            stats = {
                'length': len(series),
                'mean': float(series.mean()),
                'std': float(series.std()),
                'min': float(series.min()),
                'max': float(series.max()),
                'skewness': float(series.skew()),
                'kurtosis': float(series.kurtosis()),
                'autocorrelation_lag1': float(series.autocorr(lag=1)) if len(series) > 1 else 0,
            }
            
            # Trend and seasonality analysis
            trend_change = ((decomposition['trend'].iloc[-1] - decomposition['trend'].iloc[0]) / 
                           abs(decomposition['trend'].iloc[0])) * 100 if decomposition['trend'].iloc[0] != 0 else 0
            seasonal_amplitude = decomposition['seasonal'].max() - decomposition['seasonal'].min()
            
            # Agentic reasoning about the data
            reasoning_prompt = f"""
            Analyze this time series data and provide intelligent insights:
            
            STATISTICS: {stats}
            TREND CHANGE: {trend_change}%
            SEASONAL AMPLITUDE: {seasonal_amplitude}
            
            Provide:
            1. What patterns you observe
            2. What forecasting challenges this data presents
            3. Which models would work best and why
            4. Any data quality concerns
            5. Recommendations for preprocessing
            
            Be insightful and strategic in your analysis.
            """
            
            ai_insights = self.model.generate_content(reasoning_prompt)
            
            analysis_result = {
                'data_summary': stats,
                'trend_analysis': {
                    'trend_direction': 'upward' if trend_change > 0 else 'downward' if trend_change < 0 else 'stable',
                    'trend_magnitude_percent': round(trend_change, 2)
                },
                'seasonality_analysis': {
                    'has_seasonality': seasonal_amplitude > 0.01,
                    'seasonal_amplitude': round(seasonal_amplitude, 4)
                },
                'ai_insights': ai_insights.text,
                'recommendations': []
            }
            
            # Generate intelligent recommendations
            if abs(trend_change) > 10:
                analysis_result['recommendations'].append("Strong trend detected - consider trend-aware models")
            if seasonal_amplitude > 0.01:
                analysis_result['recommendations'].append("Seasonal patterns detected - seasonal models recommended")
            if stats['autocorrelation_lag1'] > 0.7:
                analysis_result['recommendations'].append("High autocorrelation - ARIMA models likely to perform well")
            
            return {"result": analysis_result}
            
        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}

    def _run_genetic_forecast(self, time_series_data_json: str, timestamp_col: str, data_col: str, 
                             forecast_horizon: int, seasonal_period: int = None) -> Dict:
        """Agentic forecasting with intelligent model selection and explanation"""
        try:
            df = pd.read_json(time_series_data_json, orient='split')
            
            # Preprocessing
            preprocessor = TimeSeriesPreprocessor(df, timestamp_col, data_col)
            preprocessor.handle_missing_values().handle_outliers()
            decomposition = preprocessor.decompose(period=seasonal_period)
            processed_series = preprocessor.df[data_col]

            # Genetic Model Selection
            selector = GeneticModelSelector(processed_series, forecast_horizon=forecast_horizon)
            best_model, best_params = selector.find_best_model()
            
            # Prediction
            forecast, conf_int = best_model.predict(horizon=forecast_horizon, return_conf_int=True)
            
            # Agentic explanation generation
            explanation = generate_explanation(decomposition, forecast, best_params)
            image_base64 = plot_forecast(processed_series, forecast, conf_int, decomposition)
            
            # Intelligent analysis of results
            analysis_prompt = f"""
            Analyze this forecasting result and provide strategic insights:
            
            MODEL SELECTED: {best_params.get('model_type', 'Unknown')}
            FORECAST HORIZON: {forecast_horizon}
            FORECAST MEAN: {forecast.mean():.2f}
            FORECAST RANGE: {forecast.min():.2f} to {forecast.max():.2f}
            
            Provide:
            1. Why this model was the best choice
            2. What the forecast tells us about future trends
            3. Confidence level in the predictions
            4. Potential risks or uncertainties
            5. Recommendations for monitoring and updating
            
            Be strategic and business-focused in your analysis.
            """
            
            strategic_analysis = self.model.generate_content(analysis_prompt)
            
            results = {
                "explanation": explanation,
                "strategic_analysis": strategic_analysis.text,
                "image_base64": image_base64,
                "forecast_data": forecast.to_json(orient='split'),
                "best_model_params": best_params,
                "forecast_summary": {
                    "mean_forecast": float(forecast.mean()),
                    "forecast_range": [float(forecast.min()), float(forecast.max())],
                    "confidence_interval_available": not conf_int.isnull().all().all()
                }
            }
            return {"result": results}

        except Exception as e:
            return {"error": f"Forecasting failed: {str(e)}"}

    def _compare_forecasting_models(self, time_series_data_json: str, timestamp_col: str, data_col: str, 
                                   forecast_horizon: int, models_to_compare: List[str] = None) -> Dict:
        """Agentic model comparison with intelligent evaluation"""
        try:
            if models_to_compare is None:
                models_to_compare = ['ARIMA', 'MLP', 'Transformer']
            
            df = pd.read_json(time_series_data_json, orient='split')
            
            # Preprocessing
            preprocessor = TimeSeriesPreprocessor(df, timestamp_col, data_col)
            preprocessor.handle_missing_values().handle_outliers()
            processed_series = preprocessor.df[data_col]
            
            # Split data for validation
            train_size = len(processed_series) - forecast_horizon
            train_series = processed_series.iloc[:train_size]
            test_series = processed_series.iloc[train_size:]
            
            results = {}
            
            for model_name in models_to_compare:
                try:
                    if model_name == 'ARIMA':
                        model = AutoARIMAForecaster(seasonal_period=12)
                    elif model_name == 'MLP':
                        model = MLPForecaster(lookback=forecast_horizon*2, horizon=forecast_horizon)
                    elif model_name == 'Transformer':
                        model = TransformerForecaster(lookback=forecast_horizon*2, horizon=forecast_horizon)
                    else:
                        continue
                    
                    # Train and predict
                    model.fit(train_series)
                    predictions = model.predict(horizon=forecast_horizon, return_conf_int=False)
                    
                    # Calculate metrics
                    mape = np.mean(np.abs((test_series.values - predictions.values) / test_series.values)) * 100
                    rmse = np.sqrt(np.mean((test_series.values - predictions.values) ** 2))
                    mae = np.mean(np.abs(test_series.values - predictions.values))
                    
                    results[model_name] = {
                        'mape': round(mape, 2),
                        'rmse': round(rmse, 4),
                        'mae': round(mae, 4),
                        'predictions': predictions.to_json(orient='split')
                    }
                    
                except Exception as e:
                    results[model_name] = {'error': str(e)}
            
            # Find best model
            valid_results = {k: v for k, v in results.items() if 'error' not in v}
            if valid_results:
                best_model = min(valid_results.keys(), key=lambda x: valid_results[x]['mape'])
                results['best_model'] = best_model
                results['best_model_metrics'] = valid_results[best_model]
            
            # Agentic analysis of comparison results
            comparison_prompt = f"""
            Analyze these model comparison results and provide strategic insights:
            
            RESULTS: {results}
            
            Provide:
            1. Why each model performed as it did
            2. Which model is best for this specific data and why
            3. Trade-offs between accuracy and complexity
            4. Recommendations for production deployment
            5. How to improve the worst-performing models
            
            Be analytical and strategic in your evaluation.
            """
            
            comparison_analysis = self.model.generate_content(comparison_prompt)
            results['ai_analysis'] = comparison_analysis.text
            
            return {"result": results}
            
        except Exception as e:
            return {"error": f"Model comparison failed: {str(e)}"}

    def _generate_forecast_scenarios(self, time_series_data_json: str, timestamp_col: str, data_col: str,
                                   forecast_horizon: int, scenarios: List[str] = None) -> Dict:
        """Agentic scenario planning with intelligent risk assessment"""
        try:
            if scenarios is None:
                scenarios = ['baseline', 'optimistic', 'pessimistic']
            
            df = pd.read_json(time_series_data_json, orient='split')
            
            # Preprocessing
            preprocessor = TimeSeriesPreprocessor(df, timestamp_col, data_col)
            preprocessor.handle_missing_values().handle_outliers()
            processed_series = preprocessor.df[data_col]
            
            # Use genetic selector for baseline
            selector = GeneticModelSelector(processed_series, forecast_horizon=forecast_horizon)
            baseline_model, _ = selector.find_best_model()
            baseline_forecast = baseline_model.predict(horizon=forecast_horizon, return_conf_int=False)
            
            results = {
                'baseline': baseline_forecast.to_json(orient='split'),
                'scenarios': {}
            }
            
            # Generate scenario adjustments
            for scenario in scenarios:
                if scenario == 'baseline':
                    results['scenarios'][scenario] = {
                        'forecast': baseline_forecast.to_json(orient='split'),
                        'adjustment_factor': 1.0,
                        'description': 'Baseline forecast using best model'
                    }
                elif scenario == 'optimistic':
                    optimistic_forecast = baseline_forecast * 1.15  # 15% increase
                    results['scenarios'][scenario] = {
                        'forecast': optimistic_forecast.to_json(orient='split'),
                        'adjustment_factor': 1.15,
                        'description': 'Optimistic scenario with 15% growth boost'
                    }
                elif scenario == 'pessimistic':
                    pessimistic_forecast = baseline_forecast * 0.85  # 15% decrease
                    results['scenarios'][scenario] = {
                        'forecast': pessimistic_forecast.to_json(orient='split'),
                        'adjustment_factor': 0.85,
                        'description': 'Pessimistic scenario with 15% decline'
                    }
            
            # Agentic risk analysis
            risk_prompt = f"""
            Analyze these forecast scenarios and provide risk assessment:
            
            SCENARIOS: {results['scenarios']}
            FORECAST HORIZON: {forecast_horizon}
            
            Provide:
            1. Probability assessment for each scenario
            2. Key risk factors that could trigger each scenario
            3. Early warning indicators to monitor
            4. Contingency planning recommendations
            5. How to hedge against downside risks
            
            Be strategic and risk-aware in your analysis.
            """
            
            risk_analysis = self.model.generate_content(risk_prompt)
            results['risk_analysis'] = risk_analysis.text
            
            return {"result": results}
            
        except Exception as e:
            return {"error": f"Scenario generation failed: {str(e)}"}

    def _detect_anomalies_and_patterns(self, time_series_data_json: str, timestamp_col: str, data_col: str) -> Dict:
        """Agentic anomaly detection with intelligent pattern recognition"""
        try:
            df = pd.read_json(time_series_data_json, orient='split')
            
            # Preprocessing
            preprocessor = TimeSeriesPreprocessor(df, timestamp_col, data_col)
            preprocessor.handle_missing_values()
            series = preprocessor.df[data_col]
            
            # Anomaly detection using IQR method
            Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            
            anomalies = series[(series < lower_bound) | (series > upper_bound)]
            
            # Change point detection
            rolling_mean = series.rolling(window=10, center=True).mean()
            rolling_std = series.rolling(window=10, center=True).std()
            
            mean_changes = []
            for i in range(20, len(series) - 20):
                before_mean = series.iloc[i-20:i].mean()
                after_mean = series.iloc[i:i+20].mean()
                if abs(after_mean - before_mean) > 2 * rolling_std.iloc[i]:
                    mean_changes.append({
                        'index': i,
                        'timestamp': series.index[i],
                        'change_magnitude': float(after_mean - before_mean)
                    })
            
            # Pattern analysis
            autocorr = series.autocorr(lag=1)
            seasonality_strength = abs(autocorr) if not pd.isna(autocorr) else 0
            
            results = {
                'anomalies': {
                    'count': len(anomalies),
                    'indices': anomalies.index.tolist(),
                    'values': anomalies.values.tolist()
                },
                'change_points': mean_changes[:10],
                'pattern_analysis': {
                    'autocorrelation_lag1': round(autocorr, 4) if not pd.isna(autocorr) else 0,
                    'seasonality_strength': 'strong' if seasonality_strength > 0.7 else 'moderate' if seasonality_strength > 0.3 else 'weak'
                },
                'data_quality': {
                    'missing_values': int(series.isnull().sum()),
                    'duplicate_timestamps': int(series.index.duplicated().sum()),
                    'recommendations': []
                }
            }
            
            # Agentic pattern analysis
            pattern_prompt = f"""
            Analyze these anomalies and patterns in the time series data:
            
            ANOMALIES: {results['anomalies']}
            CHANGE POINTS: {results['change_points']}
            PATTERN ANALYSIS: {results['pattern_analysis']}
            
            Provide:
            1. What these anomalies and patterns tell us about the data
            2. Potential causes for the anomalies
            3. Whether these are data quality issues or real business events
            4. How to handle these in forecasting models
            5. Recommendations for data cleaning and preprocessing
            
            Be analytical and insightful in your pattern recognition.
            """
            
            pattern_analysis = self.model.generate_content(pattern_prompt)
            results['ai_pattern_analysis'] = pattern_analysis.text
            
            # Generate recommendations
            if len(anomalies) > len(series) * 0.05:
                results['data_quality']['recommendations'].append("High number of anomalies detected - consider data cleaning")
            if len(mean_changes) > 5:
                results['data_quality']['recommendations'].append("Multiple change points detected - consider segmented modeling")
            
            return {"result": results}
            
        except Exception as e:
            return {"error": f"Anomaly detection failed: {str(e)}"}

    def _evaluate_forecast_quality(self, forecast_results: Dict, actual_data: str = None) -> Dict:
        """Agentic evaluation of forecast quality and reliability"""
        evaluation_prompt = f"""
        Evaluate the quality and reliability of this forecast:
        
        FORECAST RESULTS: {forecast_results}
        ACTUAL DATA: {actual_data if actual_data else 'Not provided'}
        
        Provide:
        1. Assessment of forecast reliability
        2. Potential sources of error
        3. Confidence level in the predictions
        4. Recommendations for improving accuracy
        5. How to validate the forecast over time
        
        Be critical and thorough in your evaluation.
        """
        
        evaluation = self.model.generate_content(evaluation_prompt)
        return {"result": {"evaluation": evaluation.text}}

    def _suggest_model_improvements(self, current_results: Dict, data_characteristics: Dict) -> Dict:
        """Agentic suggestions for model improvements"""
        improvement_prompt = f"""
        Based on these results and data characteristics, suggest improvements:
        
        CURRENT RESULTS: {current_results}
        DATA CHARACTERISTICS: {data_characteristics}
        
        Provide:
        1. Specific model improvements
        2. Feature engineering suggestions
        3. Hyperparameter tuning recommendations
        4. Alternative model approaches
        5. Data preprocessing enhancements
        
        Be creative and strategic in your suggestions.
        """
        
        improvements = self.model.generate_content(improvement_prompt)
        return {"result": {"improvements": improvements.text}}

    def process_request(self, user_query: str, time_series_data_json: str, 
                       timestamp_col: str, data_col: str, forecast_horizon: int = 30) -> Dict:
        """
        Main agentic processing method that demonstrates autonomous reasoning and decision-making
        """
        try:
            # Step 1: Agentic Planning
            logger.info("🤖 Agent starting autonomous analysis...")
            
            # Create data summary for planning
            df = pd.read_json(time_series_data_json, orient='split')
            data_summary = {
                'rows': len(df),
                'columns': len(df.columns),
                'date_range': f"{df[timestamp_col].min()} to {df[timestamp_col].max()}",
                'target_column': data_col
            }
            
            # Generate strategic plan
            plan = self._plan_analysis_strategy(user_query, data_summary)
            logger.info("📋 Strategic plan created")
            
            # Step 2: Autonomous Data Analysis
            logger.info("🔍 Conducting intelligent data analysis...")
            analysis_result = self._analyze_time_series_data(time_series_data_json, timestamp_col, data_col)
            
            # Step 3: Agentic Decision Making
            logger.info("🧠 Making intelligent decisions about forecasting approach...")
            
            # Based on analysis, decide on the best approach
            if "error" not in analysis_result:
                analysis_data = analysis_result["result"]
                
                # Agent decides what to do based on the data and user request
                if "compare" in user_query.lower() or "best model" in user_query.lower():
                    logger.info("🔄 Comparing multiple models...")
                    comparison_result = self._compare_forecasting_models(
                        time_series_data_json, timestamp_col, data_col, forecast_horizon
                    )
                    main_result = comparison_result
                elif "scenario" in user_query.lower() or "risk" in user_query.lower():
                    logger.info("📊 Generating multiple scenarios...")
                    scenario_result = self._generate_forecast_scenarios(
                        time_series_data_json, timestamp_col, data_col, forecast_horizon
                    )
                    main_result = scenario_result
                elif "anomaly" in user_query.lower() or "pattern" in user_query.lower():
                    logger.info("🔍 Detecting anomalies and patterns...")
                    anomaly_result = self._detect_anomalies_and_patterns(
                        time_series_data_json, timestamp_col, data_col
                    )
                    main_result = anomaly_result
                else:
                    logger.info("📈 Generating comprehensive forecast...")
                    forecast_result = self._run_genetic_forecast(
                        time_series_data_json, timestamp_col, data_col, forecast_horizon
                    )
                    main_result = forecast_result
            else:
                main_result = analysis_result
            
            # Step 4: Quality Evaluation
            logger.info("✅ Evaluating forecast quality...")
            if "error" not in main_result and "result" in main_result:
                evaluation_result = self._evaluate_forecast_quality(main_result["result"])
                
                # Step 5: Improvement Suggestions
                logger.info("💡 Generating improvement suggestions...")
                improvement_result = self._suggest_model_improvements(
                    main_result["result"], analysis_result.get("result", {})
                )
                
                # Combine all results
                final_result = {
                    "agent_plan": plan["result"],
                    "data_analysis": analysis_result.get("result", {}),
                    "main_results": main_result.get("result", {}),
                    "quality_evaluation": evaluation_result.get("result", {}),
                    "improvement_suggestions": improvement_result.get("result", {}),
                    "agent_reasoning": "This analysis was conducted autonomously by the agent based on data characteristics and user requirements."
                }
            else:
                final_result = {
                    "error": main_result.get("error", "Unknown error occurred"),
                    "agent_plan": plan["result"],
                    "data_analysis": analysis_result.get("result", {})
                }
            
            logger.info("🎯 Agentic analysis completed successfully!")
            return {"result": final_result}
            
        except Exception as e:
            logger.error(f"Agentic processing failed: {e}")
            return {"error": f"Agentic processing failed: {str(e)}"}

def create_agentic_forecasting_agent(api_key: str):
    """Create and return an agentic forecasting agent"""
    return AgenticForecastingAgent(api_key)