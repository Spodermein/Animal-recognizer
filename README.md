# 🐾 Animal Recognition Website

A simple web app that lets users upload an image of an animal and get back top predictions from a machine learning model.  
Built with **FastAPI** (backend) + **TensorFlow MobileNetV2** (pretrained on ImageNet) + **HTML/JS** frontend.

---

## ✨ Features
- Upload an image (JPEG/PNG/WebP).
- Backend runs inference using **MobileNetV2** pretrained on ImageNet (1,000 classes).
- Returns top-5 predicted labels with confidence scores.
- Simple frontend with drag-and-drop image upload and results table.

---

## 📂 Project Structure
animal-recognizer/
├─ backend/
│ ├─ app.py # FastAPI backend
│ ├─ requirements.txt # Backend dependencies
└─ frontend/
├─ index.html # Frontend web page


---

## ⚡ Setup & Run

### 1. Clone & create virtual environment
```bash
git clone https://github.com/your-username/animal-recognizer.git
cd animal-recognizer/backend

python -m venv .venv
. .venv/Scripts/activate   # Windows PowerShell
# OR
source .venv/bin/activate  # Linux/macOS

2. Install dependencies
pip install -r requirements.txt


requirements.txt

fastapi==0.111.0
uvicorn[standard]==0.30.0
tensorflow==2.16.1
pillow==10.4.0
python-multipart==0.0.9

3. Run backend
uvicorn app:app --reload --host 127.0.0.1 --port 8001


Visit: http://127.0.0.1:8001/docs
 to test API.

4. Run frontend
cd ../frontend
python -m http.server 5173


Visit: http://127.0.0.1:5173

🐶 Example

Upload an image of a dog:

Prediction might return something like:

Labrador retriever – 78%
Golden retriever – 12%
Flat-coated retriever – 4%


⚠️ Sometimes, if the photo has background objects (laptop, scooter, desk, etc.), the model may also predict those.
This is because the model is trained on 1,000 ImageNet categories (animals + everyday objects), so it isn’t strictly animal-only.
Predictions can also look less confident (e.g., 20–30%) when the photo is cluttered.

⚠️ Known Issues

Model can predict non-animal objects (e.g., “laptop” or “motor scooter”).

Accuracy drops if the animal is small in the frame or background dominates.

Works best when the animal is centered and clear.

🚀 Future Improvements

Filter predictions to animal-only classes.

Auto-crop the animal with an object detector before classification.

Retrain on an animal-specific dataset (e.g., iNaturalist).

Deploy to cloud (backend on Render/Railway/EC2, frontend on Netlify/Vercel).

🛠️ Tech Stack

Backend: FastAPI, Uvicorn, TensorFlow, Pillow

Frontend: HTML, CSS, Vanilla JS

Model: MobileNetV2 pretrained on ImageNet (Keras)


