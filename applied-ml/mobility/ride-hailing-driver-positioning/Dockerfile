FROM python:3.13-slim

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY app/ app/
COPY data/zones/ data/zones/
COPY data/processed/ data/processed/
COPY models/ models/
COPY outputs/ outputs/
COPY reports/final_metrics.json reports/final_metrics.json

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
