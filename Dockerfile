FROM python:3.12-slim

WORKDIR /app

# OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY scripts/ scripts/

# Pre-download the YOLO weights so cold starts are fast
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

EXPOSE 8080
ENV PORT=8080

CMD streamlit run app/dashboard.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
