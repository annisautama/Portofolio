FROM python:3.13-slim

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY data/raw/ data/raw/
COPY models/ models/

EXPOSE 8000 8501
# Default: the API. docker-compose also starts the dashboard from the same image.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
