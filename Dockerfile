FROM python:3.10

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY data ./data
COPY src ./src

# Expose API port
EXPOSE 8000

CMD ["sh", "-c", "python src/data_preprocessing.py && python src/user_based_cf.py && python src/svd_model.py && python src/content_based.py && python src/evaluate_models.py && python src/cold_start.py && uvicorn src.api:app --host 0.0.0.0 --port 8000"]
