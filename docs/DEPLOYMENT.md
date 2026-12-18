# Deployment Guide

## 1. Local Development Deployment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set a strong AUTONAV_SECRET_KEY in .env
python final.py
```

## 2. Docker Deployment (CPU & Optional GPU)
```bash
cp .env.example .env
docker compose up --build -d autonav
# Or with NVIDIA GPU (requires nvidia-container-toolkit):
docker compose --profile gpu up --build -d autonav-gpu
```

### Container Webcam Limitation
Containers do not have access to host webcams on macOS/Windows Docker Desktop. Accordingly, `docker-compose.yml` sets `AUTONAV_ALLOW_LIVE_CAMERA=false` by default and uses uploaded video analysis. On Linux hosts with a V4L2 camera, mount `--device=/dev/video0:/dev/video0` and set `AUTONAV_ALLOW_LIVE_CAMERA=true`.

## 3. Production & Security Checklist
- Set a unique 32+ byte `AUTONAV_SECRET_KEY`.
- Set `AUTONAV_SESSION_COOKIE_SECURE=true` behind HTTPS reverse proxy (Nginx/Caddy/ALB) with `proxy_buffering off` for `/events_stream` and `/video_feed`.
- Keep `AUTONAV_ALLOW_REMOTE_CAMERA=false` unless explicitly authorized.
- Mount persistent volumes for `/app/models` and `/app/uploads`.
- Minimum recommended resources: 2 vCPU / 2 GB RAM (YOLOv8n CPU); 4+ GB RAM / GPU when enabling `MiDaS_small` or `SegFormer`.
