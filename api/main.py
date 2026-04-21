from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- MODEL PATH ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "1")

model = tf.saved_model.load(MODEL_PATH)
infer = model.signatures["serving_default"]
# -------------------------------------------

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

@app.get("/ping")
def ping():
    return {"status": "ok"}

def preprocess(data):
    image = Image.open(BytesIO(data)).convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = preprocess(await file.read())
    img_batch = np.expand_dims(image, axis=0)

    # 🔥 TensorFlow Serving style input
    input_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    outputs = infer(input_tensor)
    predictions = list(outputs.values())[0].numpy()

    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0]))

    return {
        "class": predicted_class,
        "confidence": confidence
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8001)