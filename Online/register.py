import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from face_detection.blazeface import detect_face
from face_embedding.inference import get_embedding
from liveness_detection.inference import check_liveness
from config import *

cap = cv2.VideoCapture(0)

print("Look at the camera for face registration...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    face = detect_face(frame)

    if face is not None:
        live_score = check_liveness(face)

        if live_score > LIVENESS_THRESHOLD:
            embedding = get_embedding(face)
            np.save(EMBEDDING_DB, embedding)
            print("✅ Face registered successfully")
            break
        else:
            print("❌ Spoof detected. Try again.")

    cv2.imshow("Register Face", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
