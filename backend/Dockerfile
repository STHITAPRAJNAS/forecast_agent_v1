# Stage 1: Build stage with all build dependencies
FROM python:3.10-slim-buster AS builder

WORKDIR /app

# Install build tools
RUN pip install --upgrade pip

# Copy requirements and install dependencies as wheels
COPY requirements.txt.
RUN pip wheel --no-cache-dir --wheel-dir /app/wheels -r requirements.txt

# Stage 2: Final production stage
FROM python:3.10-slim-buster

WORKDIR /app

# Copy installed wheels from the builder stage
COPY --from=builder /app/wheels /wheels

# Install the dependencies from the wheels
RUN pip install --no-cache /wheels/*

# Copy the application code
COPY..

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]