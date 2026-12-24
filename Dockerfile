FROM python:3.12-slim

WORKDIR /app

# libgomp1 es necesario para OpenMP en LightGBM y XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/entrenar_artefacto.py scripts/entrenar_artefacto.py
COPY data/raw/precios_venta_bcrp_2026_1.parquet data/raw/precios_venta_bcrp_2026_1.parquet
COPY reports/auditoria_preparacion/decisiones_precios.csv reports/auditoria_preparacion/decisiones_precios.csv
COPY app.py .
COPY .streamlit/ .streamlit/

# Genera models/modelo_inmobiliario_tf1.joblib durante el build
RUN python scripts/entrenar_artefacto.py

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

