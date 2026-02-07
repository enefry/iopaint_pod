FROM python:3.10-slim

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

# Install python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir iopaint fastapi uvicorn python-multipart transformers accelerate qwen-vl-utils bitsandbytes

# Fix opencv-python issue
RUN pip uninstall -y opencv-python && \
    pip install --no-cache-dir opencv-python-headless

# Pre-download IOPaint LaMa model
RUN iopaint download --model lama

# Copy application code
COPY sources/api.py /app/api.py

# Expose port and start
EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
