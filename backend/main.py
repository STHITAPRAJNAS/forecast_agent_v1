"""
FastAPI Backend for Agent-Driven Forecasting Service
A production-ready API for time series forecasting using Google ADK agents
"""

import os
import uuid
import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np

from fastapi import FastAPI, BackgroundTasks, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn

try:
    from backend.agent.forecasting_agent import create_agentic_forecasting_agent
except ImportError:
    from agent.forecasting_agent import create_agentic_forecasting_agent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
forecasting_agent = None
tasks: Dict[str, Dict[str, Any]] = {}

# Pydantic models
class ForecastRequest(BaseModel):
    user_query: str = Field(..., min_length=1, max_length=1000, 
                           example="Generate a forecast for the next 30 days using the 'Sales' column")
    time_series_data_json: str = Field(..., description="Time series data in JSON split-oriented format")
    
    @field_validator('time_series_data_json')
    @classmethod
    def validate_json_data(cls, v):
        try:
            json.loads(v)
            return v
        except json.JSONDecodeError:
            raise ValueError('Invalid JSON format')

class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str
    created_at: datetime

class ResultResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    completed_at: Optional[datetime] = None

class HealthResponse(BaseModel):
    status: str
    agent_ready: bool
    active_tasks: int
    uptime: str

# Startup and shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events"""
    global forecasting_agent
    
    # Startup
    logger.info("Starting Agentic Forecasting Service...")
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        forecasting_agent = create_agentic_forecasting_agent(api_key)
        logger.info("Agentic forecasting agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agentic forecasting agent: {e}")
        forecasting_agent = None
    
    yield
    
    # Shutdown
    logger.info("Shutting down Forecasting Agent Service...")
    # Clean up any remaining tasks
    tasks.clear()

# Create FastAPI app
app = FastAPI(
    title="Agent-Driven Forecasting Service",
    description="A state-of-the-art time series forecasting API powered by Google ADK and Gemini 2.5 Pro",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency to check if agent is ready
def get_agent():
    if forecasting_agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecasting agent is not available"
        )
    return forecasting_agent

# Background task to run agent
async def run_agent_task(task_id: str, query: str, data_json: str):
    """Run the forecasting agent task asynchronously"""
    try:
        logger.info(f"Starting task {task_id}")
        tasks[task_id]["status"] = "processing"
        tasks[task_id]["started_at"] = datetime.utcnow()
        
        # Parse the data to extract column information
        try:
            df = pd.read_json(data_json, orient='split')
            # Auto-detect columns (simple heuristic)
            timestamp_col = df.columns[0]  # Assume first column is timestamp
            data_col = df.select_dtypes(include=[np.number]).columns[0] if len(df.select_dtypes(include=[np.number]).columns) > 0 else df.columns[1]
        except Exception as e:
            logger.error(f"Error parsing data: {e}")
            raise Exception("Invalid data format")
        
        # Run the agentic agent
        result = forecasting_agent.process_request(
            user_query=query,
            time_series_data_json=data_json,
            timestamp_col=timestamp_col,
            data_col=data_col,
            forecast_horizon=30  # Default horizon
        )
        
        if "error" not in result:
            tasks[task_id]["status"] = "completed"
            tasks[task_id]["result"] = result["result"]
            tasks[task_id]["completed_at"] = datetime.utcnow()
            logger.info(f"Task {task_id} completed successfully")
        else:
            raise Exception(result["error"])
            
    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}")
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = str(e)
        tasks[task_id]["completed_at"] = datetime.utcnow()

# API Routes
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with service information"""
    return {
        "service": "Agent-Driven Forecasting Service",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    uptime = "N/A"  # You can implement proper uptime tracking
    active_tasks = len([t for t in tasks.values() if t["status"] == "processing"])
    
    return HealthResponse(
        status="healthy" if forecasting_agent is not None else "unhealthy",
        agent_ready=forecasting_agent is not None,
        active_tasks=active_tasks,
        uptime=uptime
    )

@app.post("/forecast", response_model=TaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_forecast_task(
    request: ForecastRequest, 
    background_tasks: BackgroundTasks,
    agent=Depends(get_agent)
):
    """Create a new forecasting task"""
    task_id = str(uuid.uuid4())
    
    # Store task information
    tasks[task_id] = {
        "status": "queued",
        "query": request.user_query,
        "data_length": len(request.time_series_data_json),
        "created_at": datetime.utcnow(),
        "result": None,
        "error": None
    }
    
    # Add background task
    background_tasks.add_task(
        run_agent_task, 
        task_id, 
        request.user_query, 
        request.time_series_data_json
    )
    
    logger.info(f"Created forecasting task {task_id}")
    
    return TaskResponse(
        task_id=task_id,
        status="queued",
        message="Forecasting task created and queued for processing",
        created_at=tasks[task_id]["created_at"]
    )

@app.get("/results/{task_id}", response_model=ResultResponse)
async def get_task_results(task_id: str):
    """Get the results of a forecasting task"""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="Task not found"
        )
    
    return ResultResponse(
        task_id=task_id,
        status=task["status"],
        result=task.get("result"),
        error=task.get("error"),
        completed_at=task.get("completed_at")
    )

@app.get("/tasks", response_model=Dict[str, Any])
async def list_tasks(limit: int = 10, status_filter: Optional[str] = None):
    """List recent tasks with optional status filtering"""
    filtered_tasks = tasks.copy()
    
    if status_filter:
        filtered_tasks = {
            k: v for k, v in filtered_tasks.items() 
            if v["status"] == status_filter
        }
    
    # Sort by creation time and limit results
    sorted_tasks = sorted(
        filtered_tasks.items(), 
        key=lambda x: x[1]["created_at"], 
        reverse=True
    )[:limit]
    
    return {
        "tasks": {
            task_id: {
                "status": task["status"],
                "created_at": task["created_at"],
                "completed_at": task.get("completed_at")
            }
            for task_id, task in sorted_tasks
        },
        "total_tasks": len(tasks),
        "filtered_count": len(filtered_tasks)
    }

@app.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    """Delete a task (if not currently processing)"""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="Task not found"
        )
    
    if task["status"] == "processing":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete a task that is currently processing"
        )
    
    del tasks[task_id]
    logger.info(f"Deleted task {task_id}")
    
    return {"message": f"Task {task_id} deleted successfully"}

@app.delete("/tasks")
async def clear_completed_tasks():
    """Clear all completed and failed tasks"""
    tasks_to_delete = [
        task_id for task_id, task in tasks.items()
        if task["status"] in ["completed", "failed"]
    ]
    
    for task_id in tasks_to_delete:
        del tasks[task_id]
    
    logger.info(f"Cleared {len(tasks_to_delete)} completed/failed tasks")
    
    return {
        "message": f"Cleared {len(tasks_to_delete)} tasks",
        "remaining_tasks": len(tasks)
    }

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set to True for development
        log_level="info"
    )