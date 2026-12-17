FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD gunicorn --workers 1 --timeout 120 --bind 0.0.0.0:${PORT:-7860} app:app
