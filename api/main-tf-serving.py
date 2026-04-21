from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from io import BytesIO
from PIL import Image
import requests

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔥 OJO: nombre del modelo en Docker
ENDPOINT = "http://localhost:8501/v1/models/model:predict"

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

def preprocess(data):
    image = Image.open(BytesIO(data)).convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = preprocess(await file.read())
    img_batch = np.expand_dims(image, 0)

    response = requests.post(
        ENDPOINT,
        json={"instances": img_batch.tolist()}
    )

    preds = response.json()["predictions"][0]

    return {
        "class": CLASS_NAMES[np.argmax(preds)],
        "confidence": float(np.max(preds))
    }

@app.get("/ping")
def ping():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8001)