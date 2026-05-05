FROM python:3.10-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set up environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Hugging Face Spaces defaults to port 7860
ENV PORT=7860 

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install python dependencies using uv
# --system flag to install into system python, --no-cache to reduce image size
RUN uv sync --frozen --no-cache --no-dev

# Pre-download IOPaint LaMa model
RUN uv run iopaint download --model lama

# Pre-download NSFW detection model
RUN uv run python -c "from transformers import pipeline; pipeline('image-classification', model='viddexa/nsfw-detection-2-mini')"

# Copy application code
COPY sources/api.py /app/api.py

# Expose port and start
EXPOSE 7860
CMD ["uv", "run", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
