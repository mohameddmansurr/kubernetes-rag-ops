# Use a lightweight Python base image
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Copy requirements first (to cache dependencies)
COPY requirements.txt .

# Install dependencies
# 1. Upgrade pip to ensure it handles timeouts better
RUN pip install --upgrade pip

# 2. Install CPU-only Torch explicitly first (This prevents downloading the huge NVIDIA files)
# We set a high timeout (1000s) to accommodate slower internet
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu --default-timeout=1000

# 3. Install the rest of the requirements
RUN pip install --no-cache-dir -r requirements.txt --default-timeout=1000

# Create a directory for the AI model cache so it persists
ENV SENTENCE_TRANSFORMERS_HOME=/app/model_cache

# Download the model during the build process
# This prevents the container from trying to download 1GB of data every time it starts
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the actual application code
COPY main.py .

# Expose the port the app runs on
EXPOSE 80

# Command to run the app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
