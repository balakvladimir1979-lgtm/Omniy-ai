FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
COPY omnia_logic.py .
COPY omnia_planning.py .
COPY omnia_causal.py .
COPY learning_benchmark.py .
COPY learning_benchmark_dataset.py .
COPY learning_benchmark_api.py .
COPY learning_strategy_manifest.py .
COPY learning_strategy_api.py .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
