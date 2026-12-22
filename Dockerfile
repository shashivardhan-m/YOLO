FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTONAV_HOST=0.0.0.0 \
    AUTONAV_PORT=5000 \
    AUTONAV_ALLOW_LIVE_CAMERA=false

WORKDIR /app

# OpenCV headless system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY autonav/ ./autonav/
COPY configs/ ./configs/
COPY templates/ ./templates/
COPY static/ ./static/
COPY scripts/ ./scripts/
COPY final.py ./
COPY models/yolov8n.pt ./models/

RUN mkdir -p /app/uploads /app/models /app/reports/figures && \
    addgroup --system autonav && \
    adduser --system --ingroup autonav autonav && \
    chown -R autonav:autonav /app

USER autonav

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/health || exit 1

STOPSIGNAL SIGTERM

CMD ["python", "final.py"]
