FROM python:3.9.21-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STATE_DB=/state/state.sqlite3

WORKDIR /service
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN groupadd --gid 10001 sensor && \
    useradd --uid 10001 --gid sensor --no-create-home sensor && \
    mkdir /state && chown sensor:sensor /state

COPY app ./app
COPY models ./models

USER sensor
EXPOSE 8000
VOLUME ["/state"]
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"

# The SQLite publication queue has a single polling worker.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
