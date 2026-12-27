FROM python:3.13-slim

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY app/ app/
COPY scripts/ scripts/
COPY models/final_model.joblib models/final_model.joblib
COPY models/telematics_tariff_card.json models/telematics_tariff_card.json
# Optional: bake the sample trips into the image (needs network at build time)
RUN python scripts/download_data.py || echo "dataset download skipped; use CSV upload in the app"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
