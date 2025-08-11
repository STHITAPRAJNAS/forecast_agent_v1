# 🤖 Intelligent Forecasting Agent

A state-of-the-art, truly agentic time series forecasting system powered by **Google Agent Development Kit (ADK)** and **Gemini 2.5 Pro**. This system provides intelligent, automated forecasting with multiple specialized tools and a modern web interface.

## 🌟 Key Features

### 🧠 **Truly Agentic Architecture**
- **Gemini API Integration**: Direct integration with Google's Gemini 2.0 Flash model
- **Autonomous Reasoning**: Agent makes independent decisions about analysis approach
- **Strategic Planning**: Creates detailed analysis plans based on data and user needs
- **Intelligent Tool Selection**: Automatically chooses the best tools and models
- **Continuous Learning**: Evaluates results and suggests improvements

### 🔧 **Advanced Forecasting Capabilities**
- **Multiple Model Types**: ARIMA, MLP, Transformer, Mamba (optional)
- **Genetic Algorithm Selection**: Automatically finds the best model and parameters
- **Comprehensive Analysis**: Trend, seasonality, anomaly detection, and pattern recognition
- **Scenario Planning**: Optimistic, pessimistic, and baseline forecasts
- **Model Comparison**: Performance evaluation across multiple algorithms

### 🎯 **Agentic Capabilities**
1. **Strategic Planning**: Creates detailed analysis plans autonomously
2. **Intelligent Data Analysis**: Provides AI-powered insights about data patterns
3. **Autonomous Decision Making**: Chooses the best forecasting approach
4. **Model Comparison**: Evaluates multiple models with strategic analysis
5. **Risk Assessment**: Generates scenarios with intelligent risk analysis
6. **Pattern Recognition**: Detects anomalies with AI-powered insights
7. **Quality Evaluation**: Critically assesses forecast reliability
8. **Continuous Improvement**: Suggests model and data improvements

### 🖥️ **Modern Web Interface**
- **Streamlit Frontend**: Interactive, responsive web application
- **Real-time Monitoring**: Live task progress and status updates
- **Interactive Visualizations**: Plotly-powered charts and graphs
- **Task History**: Persistent session management
- **Health Monitoring**: Backend status and performance metrics

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   FastAPI       │    │   Google ADK    │
│   Frontend      │◄──►│   Backend       │◄──►│   Agent         │
│                 │    │                 │    │                 │
│ • Interactive   │    │ • REST API      │    │ • Gemini 2.5    │
│ • Real-time     │    │ • Task Queue    │    │ • Multi-tools   │
│ • Visualizations│    │ • Health Check  │    │ • Reasoning     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │ Forecasting     │
                       │ Engine          │
                       │                 │
                       │ • Preprocessing │
                       │ • Model Selection│
                       │ • Training      │
                       │ • Evaluation    │
                       └─────────────────┘
```

## 📁 Project Structure

```
forecasting_agent_project/
├── .venv/                                # Common virtual environment (created by uv)
├── requirements.txt                      # Combined dependencies for both backend and frontend
├── setup.sh                             # Quick setup script
├── backend/
│   ├── agent/
│   │   └── forecasting_agent.py          # Main agent with 5 specialized tools
│   ├── forecasting_engine/
│   │   ├── __init__.py                   # Package initialization
│   │   ├── preprocessor.py               # Advanced data preprocessing
│   │   ├── selector.py                   # Genetic algorithm model selection
│   │   ├── explainer.py                  # Model explanation generation
│   │   ├── visualizer.py                 # Interactive visualizations
│   │   └── models/
│   │       ├── __init__.py               # Models package
│   │       ├── base.py                   # Abstract base model
│   │       ├── base_dl.py                # Deep learning base
│   │       ├── arima.py                  # ARIMA implementation
│   │       ├── mlp.py                    # Neural network model
│   │       ├── transformer.py            # Transformer model
│   │       └── mamba.py                  # Mamba model (optional)
│   ├── main.py                           # FastAPI application
│   ├── Dockerfile                        # Multi-stage Docker build
│   └── .env.example                      # Environment variables template
├── frontend/
│   ├── app.py                            # Streamlit application
│   └── Dockerfile                        # Frontend Docker build
└── README.md                             # This file
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Gemini API Key** (get from https://makersuite.google.com/app/apikey)
- **Docker** (optional, for containerized deployment)

### 🌟 Benefits of UV Setup

- **🚀 Single Virtual Environment**: Both backend and frontend share the same environment
- **⚡ Faster Installation**: UV is 10-100x faster than pip
- **🔒 Reproducible Builds**: Lock files ensure consistent dependencies
- **📦 Better Dependency Resolution**: Automatic conflict resolution
- **🔄 Easy Management**: Simple commands from project root

### 1. Clone and Setup

```bash
git clone <repository-url>
cd forecasting_agent_project

# Option A: Using uv (recommended - faster and more reliable)
curl -LsSf https://astral.sh/uv/install.sh | sh  # Install uv if needed

# Create common virtual environment and install all dependencies
uv venv
uv pip install -r requirements.txt

# Or use the setup script:
chmod +x setup.sh && ./setup.sh

# Option B: Using traditional pip
# Create virtual environments
python -m venv backend_env
python -m venv frontend_env

# Activate backend environment
source backend_env/bin/activate  # On Windows: backend_env\Scripts\activate
cd backend
pip install -r requirements.txt

# Activate frontend environment
source ../frontend_env/bin/activate  # On Windows: frontend_env\Scripts\activate
cd ../frontend
pip install -r requirements.txt
```

### 2. Configure Gemini API

Create a `.env` file in the backend directory:

```bash
# Backend/.env
GEMINI_API_KEY=your_gemini_api_key_here
```

Get your Gemini API key from: https://makersuite.google.com/app/apikey

### 3. Start the Backend

```bash
# If using uv (from project root):
uv run python -m backend.main

# If using uv (from backend directory):
cd backend
uv run python main.py

# If using traditional pip:
cd backend
source backend_env/bin/activate
python main.py
```

The backend will be available at `http://localhost:8000`

### 4. Start the Frontend

```bash
# If using uv (from project root):
uv run streamlit run frontend/app.py

# If using uv (from frontend directory):
cd frontend
uv run streamlit run app.py

# If using traditional pip:
cd frontend
source frontend_env/bin/activate
streamlit run app.py
```

The frontend will be available at `http://localhost:8501`

## 🎯 Running the Application

### Quick Start (Recommended)
```bash
# Start backend (in one terminal)
uv run python -m backend.main

# Start frontend (in another terminal)
uv run streamlit run frontend/app.py
```

### Alternative: Using Traditional Virtual Environments
```bash
# Backend
cd backend
source backend_env/bin/activate
python main.py

# Frontend
cd frontend
source frontend_env/bin/activate
streamlit run app.py
```

## 🐳 Docker Deployment

### Backend Container

```bash
cd backend
docker build -t forecasting-backend .
docker run -p 8000:8000 --env-file .env forecasting-backend
```

### Frontend Container

```bash
cd frontend
docker build -t forecasting-frontend .
docker run -p 8501:8501 forecasting-frontend
```

### Docker Compose (Recommended)

Create a `docker-compose.yml` file:

```yaml
version: '3.8'
services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    env_file:
      - ./backend/.env
    environment:
      - GOOGLE_APPLICATION_CREDENTIALS=/app/credentials.json
    volumes:
      - ./backend/credentials.json:/app/credentials.json:ro

  frontend:
    build: ./frontend
    ports:
      - "8501:8501"
    depends_on:
      - backend
    environment:
      - BACKEND_URL=http://backend:8000
```

Run with:
```bash
docker-compose up --build
```

## 🎯 Usage Guide

### 1. **Data Upload**
- Upload a CSV file with timestamp and value columns
- Or use the built-in sample data for testing
- The system automatically detects column types

### 2. **Analysis Request**
Describe your forecasting needs in natural language:
- *"Generate a forecast for the next 30 days"*
- *"Compare different models and find the best one"*
- *"Create optimistic and pessimistic scenarios"*
- *"Detect anomalies in my data"*

### 3. **Agent Processing**
The agent will:
1. **Analyze** your data characteristics
2. **Select** the best forecasting approach
3. **Train** multiple models if needed
4. **Generate** comprehensive results
5. **Explain** the findings in plain English

### 4. **Results Review**
View results in organized tabs:
- **Forecast**: Numerical predictions and metrics
- **Visualization**: Interactive charts and plots
- **Analysis**: Model explanations and insights
- **Details**: Technical parameters and metadata

## 🔧 API Reference

### Endpoints

- `GET /` - Service information
- `GET /health` - Health check
- `POST /forecast` - Create forecasting task
- `GET /results/{task_id}` - Get task results
- `GET /tasks` - List recent tasks
- `DELETE /tasks/{task_id}` - Delete task
- `DELETE /tasks` - Clear completed tasks

### Example API Usage

```python
import requests

# Submit forecasting task
response = requests.post("http://localhost:8000/forecast", json={
    "user_query": "Forecast sales for next 30 days",
    "time_series_data_json": df.to_json(orient='split')
})

task_id = response.json()["task_id"]

# Poll for results
while True:
    result = requests.get(f"http://localhost:8000/results/{task_id}").json()
    if result["status"] == "completed":
        print(result["result"])
        break
    time.sleep(2)
```

## 🛠️ Development

### Adding New Models

1. Create a new model file in `backend/forecasting_engine/models/`
2. Inherit from `BaseModel` or `BaseDeepLearningForecaster`
3. Implement required methods: `fit()`, `predict()`
4. Add to the genetic selector in `selector.py`

### Adding New Tools

1. Create a new tool function in `backend/agent/forecasting_agent.py`
2. Use `FunctionTool.from_function()` to create the tool
3. Add to the agent's tools list
4. Update the agent's instruction prompt

### Testing

```bash
cd backend
pytest tests/ -v
```

## 🔒 Security Considerations

- **API Keys**: Store Google ADK API keys securely
- **CORS**: Configure CORS appropriately for production
- **Rate Limiting**: Implement rate limiting for API endpoints
- **Authentication**: Add authentication for production use
- **Data Privacy**: Ensure data is not logged or stored unnecessarily

## 📊 Performance Optimization

- **Model Caching**: Cache trained models for reuse
- **Async Processing**: Use background tasks for long-running operations
- **Resource Management**: Monitor memory and CPU usage
- **Database**: Use Redis or PostgreSQL for task storage in production

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

- **Documentation**: Check the inline code comments
- **Issues**: Report bugs via GitHub issues
- **Discussions**: Use GitHub discussions for questions
- **Email**: Contact the maintainers for enterprise support

## 🔮 Roadmap

- [ ] **Real-time Streaming**: Support for real-time data streams
- [ ] **Ensemble Methods**: Advanced ensemble forecasting techniques
- [ ] **Custom Models**: User-defined model architectures
- [ ] **Multi-variate Forecasting**: Support for multiple variables
- [ ] **Cloud Deployment**: One-click cloud deployment scripts
- [ ] **Mobile App**: React Native mobile application
- [ ] **Enterprise Features**: Multi-tenant support and advanced security

---

**Built with ❤️ using Gemini 2.0 Flash, FastAPI, and Streamlit** 