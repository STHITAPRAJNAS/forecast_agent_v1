"""
Advanced Streamlit Frontend for Agent-Driven Forecasting Service
A modern, interactive interface for time series forecasting
"""

import streamlit as st
import pandas as pd
import requests
import time
import base64
import json
from io import BytesIO
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

# --- Configuration ---
st.set_page_config(
    page_title="🤖 Intelligent Forecasting Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .status-processing {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
BACKEND_URL = st.secrets.get("BACKEND_URL", "http://localhost:8000")

# --- Session State Management ---
if 'current_task_id' not in st.session_state:
    st.session_state.current_task_id = None
if 'task_history' not in st.session_state:
    st.session_state.task_history = []

# --- Helper Functions ---
def check_backend_health():
    """Check if the backend is available"""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return response.status_code == 200, response.json()
    except:
        return False, None

def load_sample_data():
    """Load sample time series data for demonstration"""
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    np.random.seed(42)
    
    # Create realistic time series with trend and seasonality
    trend = np.linspace(100, 150, len(dates))
    seasonal = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
    noise = np.random.normal(0, 5, len(dates))
    
    sales = trend + seasonal + noise
    sales = np.maximum(sales, 0)  # Ensure non-negative values
    
    return pd.DataFrame({
        'Date': dates,
        'Sales': sales
    })

def create_interactive_plot(df, title="Time Series Data"):
    """Create an interactive plot using Plotly"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df.iloc[:, 0],  # First column as x-axis
        y=df.iloc[:, 1],  # Second column as y-axis
        mode='lines+markers',
        name='Data',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=4)
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=df.columns[0],
        yaxis_title=df.columns[1],
        hovermode='x unified',
        showlegend=True,
        height=400
    )
    
    return fig

def display_forecast_results(result_data):
    """Display agentic forecast results in an organized way"""
    if not result_data:
        st.error("No results to display")
        return
    
    # Create tabs for different result sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🤖 Agent Plan", "📊 Results", "📈 Visualization", "🔍 Analysis", "💡 Insights"])
    
    with tab1:
        st.subheader("🤖 Agent's Strategic Plan")
        if "agent_plan" in result_data:
            st.markdown(result_data["agent_plan"])
        else:
            st.info("No strategic plan available")
    
    with tab2:
        st.subheader("📊 Main Results")
        
        # Display main results based on what's available
        if "main_results" in result_data:
            main_results = result_data["main_results"]
            
            # Check for forecast results
            if "forecast_summary" in main_results:
                summary = main_results["forecast_summary"]
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Mean Forecast", f"{summary['mean_forecast']:.2f}")
                with col2:
                    forecast_range = summary['forecast_range']
                    st.metric("Forecast Range", f"{forecast_range[0]:.2f} - {forecast_range[1]:.2f}")
                with col3:
                    st.metric("Confidence Interval", "Available" if summary['confidence_interval_available'] else "Not Available")
            
            # Display forecast data if available
            if "forecast_data" in main_results:
                try:
                    forecast_df = pd.read_json(main_results["forecast_data"], orient='split')
                    st.dataframe(forecast_df, use_container_width=True)
                except:
                    st.warning("Could not parse forecast data")
            
            # Display other results
            if "scenarios" in main_results:
                st.subheader("📊 Scenarios")
                for scenario_name, scenario_data in main_results["scenarios"].items():
                    with st.expander(f"Scenario: {scenario_name}"):
                        st.write(scenario_data["description"])
                        st.metric("Adjustment Factor", scenario_data["adjustment_factor"])
            
            if "best_model" in main_results:
                st.subheader("🏆 Best Model")
                st.write(f"**Selected Model:** {main_results['best_model']}")
                if "best_model_metrics" in main_results:
                    metrics = main_results["best_model_metrics"]
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("MAPE", f"{metrics['mape']}%")
                    with col2:
                        st.metric("RMSE", f"{metrics['rmse']:.4f}")
                    with col3:
                        st.metric("MAE", f"{metrics['mae']:.4f}")
        else:
            st.info("No main results available")
    
    with tab3:
        st.subheader("📈 Visualizations")
        
        # Display visualizations from main results
        if "main_results" in result_data and "image_base64" in result_data["main_results"]:
            try:
                image_data = base64.b64decode(result_data["main_results"]["image_base64"])
                st.image(image_data, use_column_width=True)
            except:
                st.warning("Could not display visualization")
        else:
            st.info("No visualization available")
    
    with tab4:
        st.subheader("🔍 Data Analysis")
        
        if "data_analysis" in result_data:
            analysis = result_data["data_analysis"]
            
            # Display AI insights
            if "ai_insights" in analysis:
                st.subheader("🧠 AI Insights")
                st.markdown(analysis["ai_insights"])
            
            # Display trend analysis
            if "trend_analysis" in analysis:
                st.subheader("📈 Trend Analysis")
                trend = analysis["trend_analysis"]
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Trend Direction", trend["trend_direction"])
                with col2:
                    st.metric("Trend Magnitude", f"{trend['trend_magnitude_percent']}%")
            
            # Display recommendations
            if "recommendations" in analysis and analysis["recommendations"]:
                st.subheader("💡 Recommendations")
                for rec in analysis["recommendations"]:
                    st.write(f"• {rec}")
    
    with tab5:
        st.subheader("💡 Quality & Improvements")
        
        # Display quality evaluation
        if "quality_evaluation" in result_data:
            st.subheader("✅ Quality Evaluation")
            if "evaluation" in result_data["quality_evaluation"]:
                st.markdown(result_data["quality_evaluation"]["evaluation"])
        
        # Display improvement suggestions
        if "improvement_suggestions" in result_data:
            st.subheader("🚀 Improvement Suggestions")
            if "improvements" in result_data["improvement_suggestions"]:
                st.markdown(result_data["improvement_suggestions"]["improvements"])
        
        # Display agent reasoning
        if "agent_reasoning" in result_data:
            st.subheader("🤖 Agent Reasoning")
            st.info(result_data["agent_reasoning"])

# --- Main UI ---
st.markdown('<h1 class="main-header">🤖 Intelligent Forecasting Agent</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Powered by Google ADK and Gemini 2.5 Pro</p>', unsafe_allow_html=True)

# Check backend health
health_status, health_data = check_backend_health()

if not health_status:
    st.error("❌ Backend service is not available. Please ensure the backend is running.")
    st.stop()

# Display health status
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Backend Status", "🟢 Healthy" if health_data['agent_ready'] else "🔴 Unhealthy")
with col2:
    st.metric("Agent Ready", "✅ Yes" if health_data['agent_ready'] else "❌ No")
with col3:
    st.metric("Active Tasks", health_data['active_tasks'])
with col4:
    st.metric("Service Uptime", health_data['uptime'])

# --- Sidebar Controls ---
st.sidebar.header("🎛️ Controls")

# Data upload section
st.sidebar.subheader("1. Data Input")
upload_option = st.sidebar.radio(
    "Choose data source:",
    ["Upload CSV", "Use Sample Data"]
)

if upload_option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload your CSV file",
        type="csv",
        help="Upload a CSV file with timestamp and value columns"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            
            # Show data preview
            with st.sidebar.expander("📋 Data Preview"):
                st.dataframe(df.head(), use_container_width=True)
                
        except Exception as e:
            st.sidebar.error(f"❌ Error reading file: {e}")
            df = None
else:
    df = load_sample_data()
    st.sidebar.success("✅ Sample data loaded")
    
    with st.sidebar.expander("📋 Sample Data Preview"):
        st.dataframe(df.head(), use_container_width=True)

# Column selection
if df is not None:
    st.sidebar.subheader("2. Column Selection")
    
    # Auto-detect timestamp column
    timestamp_col = st.sidebar.selectbox(
        "Timestamp Column:",
        df.columns,
        index=0 if 'date' in df.columns[0].lower() or 'time' in df.columns[0].lower() else 0
    )
    
    # Auto-detect value column
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        value_col = st.sidebar.selectbox(
            "Value Column:",
            numeric_cols,
            index=0
        )
    else:
        st.sidebar.error("No numeric columns found in the data")
        value_col = None
    
    # Forecast parameters
    st.sidebar.subheader("3. Forecast Parameters")
    forecast_horizon = st.sidebar.slider(
        "Forecast Horizon (periods):",
        min_value=1,
        max_value=100,
        value=30,
        help="Number of future periods to forecast"
    )
    
    # User query
    st.sidebar.subheader("4. Analysis Request")
    user_query = st.sidebar.text_area(
        "Describe your forecasting needs:",
        value="Generate a comprehensive forecast for the next 30 days and provide detailed analysis of trends and seasonality.",
        height=100,
        help="Describe what kind of analysis you want. Be specific about your requirements."
    )
    
    # Action buttons
    st.sidebar.subheader("5. Execute")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        run_button = st.button("🚀 Run Forecast", type="primary", use_container_width=True)
    
    with col2:
        if st.button("🔄 Refresh Status", use_container_width=True):
            st.rerun()

# --- Main Content Area ---
if df is not None and value_col is not None:
    # Data visualization
    st.subheader("📊 Data Overview")
    
    # Create interactive plot
    plot_df = df[[timestamp_col, value_col]].copy()
    plot_df[timestamp_col] = pd.to_datetime(plot_df[timestamp_col])
    plot_df = plot_df.sort_values(timestamp_col)
    
    fig = create_interactive_plot(plot_df, f"{value_col} Over Time")
    st.plotly_chart(fig, use_container_width=True)
    
    # Data statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Data Points", len(df))
    with col2:
        st.metric("Mean", f"{df[value_col].mean():.2f}")
    with col3:
        st.metric("Std Dev", f"{df[value_col].std():.2f}")
    with col4:
        st.metric("Date Range", f"{plot_df[timestamp_col].min().date()} to {plot_df[timestamp_col].max().date()}")

# --- Task Execution ---
if run_button and df is not None and value_col is not None:
    with st.spinner("🔄 Preparing data and submitting task..."):
        try:
            # Prepare data for backend
            data_json = df.to_json(orient='split', date_format='iso')
            
            # Submit task
            response = requests.post(
                f"{BACKEND_URL}/forecast",
                json={
                    "user_query": user_query,
                    "time_series_data_json": data_json
                },
                timeout=30
            )
            response.raise_for_status()
            
            task_info = response.json()
            task_id = task_info["task_id"]
            st.session_state.current_task_id = task_id
            
            st.success(f"✅ Task submitted successfully! Task ID: `{task_id}`")
            
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Failed to submit task: {e}")
            st.stop()

# --- Task Monitoring ---
if st.session_state.current_task_id:
    st.subheader("🔄 Task Progress")
    
    # Create a placeholder for progress updates
    progress_placeholder = st.empty()
    result_placeholder = st.empty()
    
    # Poll for results
    task_id = st.session_state.current_task_id
    status = "processing"
    start_time = time.time()
    
    with progress_placeholder.container():
        progress_bar = st.progress(0, text="Agent is analyzing your data...")
        status_text = st.empty()
    
    while status == "processing":
        try:
            result_response = requests.get(f"{BACKEND_URL}/results/{task_id}", timeout=10)
            result_response.raise_for_status()
            result_data = result_response.json()
            status = result_data.get("status")
            
            # Update progress
            elapsed_time = time.time() - start_time
            progress_value = min(int(elapsed_time * 2), 90)
            
            if status == "processing":
                progress_bar.progress(progress_value, text=f"🔄 Processing... ({elapsed_time:.1f}s)")
            elif status == "completed":
                progress_bar.progress(100, text="✅ Task completed!")
                status_text.success("Forecast generated successfully!")
                
                # Display results
                with result_placeholder.container():
                    display_forecast_results(result_data.get("result"))
                
                # Add to history
                st.session_state.task_history.append({
                    "task_id": task_id,
                    "timestamp": datetime.now(),
                    "status": "completed",
                    "query": user_query
                })
                break
                
            elif status == "failed":
                progress_bar.progress(100, text="❌ Task failed!")
                error_details = result_data.get("error", "Unknown error")
                status_text.error(f"Task failed: {error_details}")
                break
            
            time.sleep(2)  # Poll every 2 seconds
            
        except requests.exceptions.RequestException as e:
            progress_bar.progress(100, text="❌ Connection error!")
            status_text.error(f"Error polling for results: {e}")
            break

# --- Task History ---
if st.session_state.task_history:
    st.subheader("📚 Task History")
    
    for task in reversed(st.session_state.task_history[-5:]):  # Show last 5 tasks
        with st.expander(f"Task {task['task_id'][:8]}... - {task['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}"):
            st.write(f"**Query:** {task['query']}")
            st.write(f"**Status:** {task['status']}")

# --- Footer ---
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ using Google ADK, Gemini 2.5 Pro, FastAPI, and Streamlit</p>
        <p>For support and documentation, visit the project repository</p>
    </div>
    """,
    unsafe_allow_html=True
)