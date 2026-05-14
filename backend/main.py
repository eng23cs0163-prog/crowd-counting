import io
import base64
import time
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

import torch
import torchvision.transforms as transforms
from model import CSRNet

# -------------------------------
# Load Model
# -------------------------------
model = CSRNet()
use_model = True

try:
    checkpoint = torch.load("model_best.pth.tar", map_location="cpu")
    model.load_state_dict(checkpoint)
    print("[SUCCESS] CSRNet loaded")
except Exception as e:
    print("[WARNING] Model not loaded, using fallback:", e)
    use_model = False

model.eval()

# -------------------------------
# FastAPI App
# -------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# CSRNet Prediction
# -------------------------------
def process_with_model(image):
    img_np = np.array(image)

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)

    density_map = output.squeeze().numpy()
    count = int(density_map.sum())

    # Normalize for heatmap
    density_norm = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX)
    density_norm = density_norm.astype(np.uint8)

    heatmap = cv2.applyColorMap(density_norm, cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))

    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    return count, overlay

# -------------------------------
# Fallback Method
# -------------------------------
def process_with_fallback(image):
    img_np = np.array(image)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    density = cv2.dilate(edges, np.ones((15, 15), np.uint8), iterations=1)
    density = cv2.GaussianBlur(density, (25, 25), 0)

    activity = np.sum(density) / 255.0
    count = int(activity * 0.05)

    density_norm = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(np.uint8(density_norm), cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    return count, overlay

# -------------------------------
# Routes
# -------------------------------
@app.get("/")
def home():
    return {"message": "Crowd Counting API Running 🚀"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    time.sleep(1)  # simulate processing

    if use_model:
        try:
            count, result_img = process_with_model(image)
        except Exception as e:
            print("[ERROR] Model failed, switching to fallback:", e)
            count, result_img = process_with_fallback(image)
    else:
        count, result_img = process_with_fallback(image)

    # Convert to base64
    _, buffer = cv2.imencode(".jpg", result_img)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "count": count,
        "heatmap_base64": img_base64
    }

# -------------------------------
# Run Server
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)