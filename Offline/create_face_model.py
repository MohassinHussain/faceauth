# Offline/create_face_model.py

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from face_embedding.mobilenetv3_model import build_embedding_model


MODEL_PATH = "models/face_embedding_model.h5"

os.makedirs("models", exist_ok=True)

model = build_embedding_model()
model.save(MODEL_PATH)

print(f"✅ Face embedding model created at {MODEL_PATH}")
print("⚠️ NOTE: This model is NOT trained yet (placeholder).")
