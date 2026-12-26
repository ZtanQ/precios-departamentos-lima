FROM python:3.12-slim

WORKDIR /app

# libgomp1 es necesario para OpenMP en LightGBM y XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY models/modelo_inmobiliario_tf1.joblib models/modelo_inmobiliario_tf1.joblib
COPY app.py .
COPY .streamlit/ .streamlit/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

