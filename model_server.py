import os
import sys

os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from torchvision.models import resnet18, ResNet18_Weights
import onnxruntime as ort
import base64
import cv2
import numpy as np
from aiohttp import web
from concurrent.futures import ThreadPoolExecutor
import asyncio
import time

# ImageNet normalisation constants (mean and std per channel)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Load or export the ONNX model at startup
onnx_path = "resnet18.onnx"
if not os.path.exists(onnx_path):
    print("Exporting model to ONNX...")
    _torch_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    _torch_model.eval()
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(
        _torch_model, dummy, onnx_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    print("Export done.")

# Configure ONNX Runtime: 1 thread per inference so multiple replicas
# don't fight over CPU cores — latency stays predictable under load
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(onnx_path, sess_options=sess_options)

# ImageNet class labels used to convert output indices to human-readable names
CATEGORIES = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]

# One inference at a time per replica (project spec: "Replicas do not queue any
# query, they just perform inference on a query at a time"). The pod is limited to
# 1 CPU, so max_workers=os.cpu_count() would let the *node's* core count of
# inferences time-slice a single core — inflating per-query latency and making
# throughput unpredictable. A single worker keeps latency stable and matches the
# autoscaler's CAPACITY_RPS model; backpressure/queuing lives at the dispatcher.
executor = ThreadPoolExecutor(max_workers=1)

# Warmup: run one dummy inference so the first real request is not slower
session.run(None, {"input": np.zeros((1, 3, 224, 224), dtype=np.float32)})
print("Server ready — 1 thread/inference, concurrent via executor, ONNX Runtime")


def preprocess(img_b64: str) -> np.ndarray:
    """Decode a base64 JPEG string and return a normalised (1,3,224,224) float32 array.

    Steps:
      1. Base64-decode → raw bytes → OpenCV image (BGR)
      2. Convert BGR to RGB (ResNet18 was trained on RGB images)
      3. Resize to 256×256 then centre-crop to 224×224 (standard ImageNet pipeline)
      4. Normalise with ImageNet mean and std
      5. Transpose HWC → CHW and add batch dimension
    """
    arr = np.frombuffer(base64.b64decode(img_b64), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    img = img[16:240, 16:240]   # centre crop: remove 16px border on each side
    img = img.astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def infer_one(img_b64: str) -> list[str]:
    """Run ResNet18 inference on a single base64-encoded image.

    Returns the top-5 ImageNet class labels sorted by confidence (highest first).
    Called from a thread pool so multiple requests can run concurrently even though
    each uses only 1 CPU thread.
    """
    t = time.perf_counter()
    pred = session.run(None, {"input": preprocess(img_b64)})[0][0]
    indices = np.argsort(pred)[-1:-6:-1]   # indices of top-5 scores, descending
    labels = [CATEGORIES[i] for i in indices]
    print(f"Inference: {round(time.perf_counter() - t, 3)}s", flush=True)
    return labels


app = web.Application(client_max_size=10 * 1024 * 1024)


async def infer_handler(request):
    """Handle POST /infer — accepts {"image": "<base64>"}, returns JSON list of labels.

    Offloads the blocking ONNX inference to a thread pool so the async event loop
    is never blocked and can continue accepting new requests while inference runs.
    """
    req = await request.json()
    loop = asyncio.get_running_loop()
    labels = await loop.run_in_executor(executor, infer_one, req["image"])
    return web.json_response(labels)


async def health_handler(request):
    """Handle GET /health — used by Kubernetes readiness and liveness probes.

    Returns 200 OK as soon as the server is up. The ONNX model is loaded
    before this server starts, so a 200 here means the model is ready.
    """
    return web.Response(text="ok")


app.add_routes([
    web.post("/infer", infer_handler),
    web.get("/health", health_handler),
])

if __name__ == '__main__':
    web.run_app(app, host="0.0.0.0", port=8010, access_log=None)
