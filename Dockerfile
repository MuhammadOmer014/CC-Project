FROM python:3.11-slim

WORKDIR /app

# OpenCV runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CPU wheel
RUN pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    aiohttp==3.9.5 \
    onnxruntime==1.18.0 \
    opencv-python-headless==4.9.0.80 \
    "numpy<2"

# Pre-exported model — avoids ONNX export at container startup
COPY resnet18.onnx .
COPY model_server.py .

EXPOSE 8010

CMD ["python", "model_server.py"]
