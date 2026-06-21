import requests, base64, cv2, numpy as np

img = np.zeros((224, 224, 3), np.uint8)
_, buf = cv2.imencode('.jpg', img)
b64 = base64.b64encode(buf).decode()

r = requests.post('http://localhost:8080/infer', json={'image': b64}, timeout=30)
print('Status:', r.status_code)
print('Labels:', r.json()[:3])
print('PASS' if r.status_code == 200 else 'FAIL')
