# Offline/create_liveness_model.py

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from liveness_detection.mobilenetv2_model import build_liveness_model



MODEL_PATH = "models/liveness_model.h5"

os.makedirs("models", exist_ok=True)

model = build_liveness_model()
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.save(MODEL_PATH)

print(f"✅ Liveness detection model created at {MODEL_PATH}")
print("⚠️ NOTE: This model is NOT trained yet.")
