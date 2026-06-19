FROM python:3.11-slim

# Install system dependencies (including tesseract)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential \
       tesseract-ocr \
       libtesseract-dev \
       libleptonica-dev \
       pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY . /app

# Ensure Tesseract command path inside container
ENV TESSERACT_CMD=/usr/bin/tesseract
ENV DATABASE_URL=sqlite:///./mozhiflow.db
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
