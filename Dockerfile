FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMNIA_STATIC_DIR=/app/public PORT=8000
WORKDIR /app
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/main.py ./main.py
COPY backend/omnia_logic.py ./omnia_logic.py
COPY backend/omnia_planning.py ./omnia_planning.py
COPY backend/omnia_plan_executor.py ./omnia_plan_executor.py
COPY backend/omnia_causal.py ./omnia_causal.py
COPY backend/omnia_probability.py ./omnia_probability.py
COPY backend/omnia_discrete_probability.py ./omnia_discrete_probability.py
COPY backend/learning_benchmark.py ./learning_benchmark.py
COPY backend/learning_benchmark_dataset.py ./learning_benchmark_dataset.py
COPY backend/learning_benchmark_api.py ./learning_benchmark_api.py
COPY backend/learning_strategy_manifest.py ./learning_strategy_manifest.py
COPY backend/learning_strategy_api.py ./learning_strategy_api.py
COPY index.html app.js styles.css manifest.webmanifest sw.js ./public/
COPY icons ./public/icons
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health', timeout=3)"
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
