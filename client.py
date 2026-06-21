import requests
import cv2
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SERVER = "http://127.0.0.1:8080"


def encode_image(path: str) -> str:
    im = cv2.imread(path)
    im = cv2.resize(im, dsize=(256, 256), interpolation=cv2.INTER_CUBIC)
    return base64.b64encode(cv2.imencode(".jpeg", im)[1].tobytes()).decode("utf-8")


def send(args):
    idx, path, encoded = args
    sess = requests.Session()
    t = time.perf_counter()
    resp = sess.post(
        f"{SERVER}/infer",
        data=json.dumps({"image": encoded}),
        headers={"Content-Type": "application/json"},
    )
    elapsed = round(time.perf_counter() - t, 3)
    return idx, path, resp.json(), elapsed


image_paths = [
    "images/image-resources2.jpg",
    "images/1.jpg", "images/2.jpg", "images/3.jpg", "images/4.jpg",
    "images/5.jpg", "images/6.jpg", "images/7.jpg", "images/8.jpg",
    "images/9.jpg", "images/10.jpg", "images/11.jpg", "images/12.jpg",
    "images/13.jpg", "images/15.jpg", "images/16.jpg", "images/17.jpg",
    "images/18.jpg", "images/19.jpg", "images/20.jpg", "images/21.jpg",
    "images/22.jpg", "images/23.jpg", "images/24.jpg", "images/25.jpg",
    "images/26.jpg", "images/27.jpg", "images/28.jpg",
]

# Encode all images in parallel
print("Encoding images...")
with ThreadPoolExecutor() as pool:
    encoded_images = list(pool.map(encode_image, image_paths))

# Send all 28 requests concurrently
print(f"Sending {len(image_paths)} requests in parallel...")
t_start = time.perf_counter()

with ThreadPoolExecutor(max_workers=len(image_paths)) as pool:
    futures = [
        pool.submit(send, (i, path, enc))
        for i, (path, enc) in enumerate(zip(image_paths, encoded_images))
    ]
    raw_results = [f.result() for f in as_completed(futures)]

total = round(time.perf_counter() - t_start, 3)

raw_results.sort(key=lambda x: x[0])
latencies = [r[3] for r in raw_results]

for idx, path, labels, elapsed in raw_results:
    print(f"Image {idx+1:2d} ({path}): {labels[0]}  [{elapsed}s]")

print(f"\nTotal wall time : {total}s")
print(f"Avg per-image   : {sum(latencies)/len(latencies):.3f}s")
print(f"Max per-image   : {max(latencies):.3f}s")
print(f"p99 latency     : {sorted(latencies)[int(len(latencies)*0.99)-1]:.3f}s")
