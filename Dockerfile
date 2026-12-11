FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# dependencies first, so this layer is cached when only code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# model + price snapshot (built by: python -m quantcast.serving.build_artifacts)
COPY artifacts ./artifacts
ENV QUANTCAST_ARTIFACTS=/app/artifacts PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://localhost:'+os.environ.get('PORT','8000')+'/health')"
CMD ["sh", "-c", "uvicorn quantcast.serving.app:create_app --factory --host 0.0.0.0 --port ${PORT}"]
