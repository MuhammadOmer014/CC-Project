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

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(onnx_path, sess_options=sess_options)

CATEGORIES = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]

# ONNX Runtime is thread-safe — shared session handles concurrent requests
executor = ThreadPoolExecutor(max_workers=os.cpu_count())

session.run(None, {"input": np.zeros((1, 3, 224, 224), dtype=np.float32)})
print("Server ready — 1 thread/inference, concurrent via executor, ONNX Runtime")


def preprocess(img_b64: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(img_b64), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    img = img[16:240, 16:240]
    img = img.astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def infer_one(img_b64: str) -> list[str]:
    t = time.perf_counter()
    pred = session.run(None, {"input": preprocess(img_b64)})[0][0]
    indices = np.argsort(pred)[-1:-6:-1]
    labels = [CATEGORIES[i] for i in indices]
    print(f"Inference: {round(time.perf_counter() - t, 3)}s", flush=True)
    return labels


app = web.Application(client_max_size=10 * 1024 * 1024)


async def infer_handler(request):
    req = await request.json()
    loop = asyncio.get_running_loop()
    labels = await loop.run_in_executor(executor, infer_one, req["image"])
    return web.json_response(labels)


async def health_handler(request):
    return web.Response(text="ok")


app.add_routes([
    web.post("/infer", infer_handler),
    web.get("/health", health_handler),
])

if __name__ == '__main__':
    web.run_app(app, host="0.0.0.0", port=8010, access_log=None)
