#!/bin/bash

# Forecasting Agent Project Setup Script
# This script sets up the project using uv for dependency management

set -e

echo "🚀 Setting up Forecasting Agent Project with UV..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source ~/.bashrc  # or source ~/.zshrc for zsh users
fi

echo "✅ UV is installed"

# Create .env file if it doesn't exist
if [ ! -f "backend/.env" ]; then
    echo "📝 Creating .env file..."
    cp backend/.env.example backend/.env
    echo "⚠️  Please edit backend/.env and add your GEMINI_API_KEY"
else
    echo "✅ .env file already exists"
fi

# Install dependencies with uv
echo "📦 Creating common virtual environment..."
uv venv

echo "📦 Installing all dependencies..."
uv pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "🎯 Next steps:"
echo "1. Edit backend/.env and add your GEMINI_API_KEY"
echo "2. Start the backend: uv run python -m backend.main"
echo "3. Start the frontend: uv run streamlit run frontend/app.py"
echo ""
echo "💡 All commands should be run from the project root directory"
echo ""
echo "🌐 Backend will be available at: http://localhost:8000"
echo "🌐 Frontend will be available at: http://localhost:8501" 