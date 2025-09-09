# backend/app.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import numpy as np
import tensorflow as tf

# ---- Load model once on startup
model = tf.keras.applications.mobilenet_v2.MobileNetV2(weights="imagenet")
preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
decode = tf.keras.applications.mobilenet_v2.decode_predictions
IMG_SIZE = (224, 224)

app = FastAPI(title="Animal Recognition API")

# Dev-friendly CORS. In production, set specific origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # replace with ["https://your-frontend.com"] in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "Animal Recognition API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Validate content type
        if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=400, detail="Please upload a JPEG/PNG/WEBP image.")

        # Read image bytes
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        image = image.resize(IMG_SIZE)

        # Preprocess
        x = np.array(image, dtype=np.float32)
        x = np.expand_dims(x, axis=0)
        x = preprocess(x)

        # Predict
        preds = model.predict(x)
        decoded = decode(preds, top=5)[0]  # [(class_id, class_name, prob), ...]

        # Keep only animal-like labels (optional heuristic)
        # For now, return top-5 directly
        results = [
            {"label": name.replace("_", " "), "prob": float(round(prob, 4))}
            for (_, name, prob) in decoded
        ]

        return {"results": results}
    except Exception as e:
        # Useful error for debugging
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
