import cv2
import numpy as np
from face_detection.blazeface import detect_face
from face_embedding.inference import get_embedding
from liveness_detection.inference import check_liveness
from utils.similarity import cosine_similarity
from config import *

stored_embedding = np.load(EMBEDDING_DB)

cap = cv2.VideoCapture(0)
print("Authenticating user...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    face = detect_face(frame)

    if face is not None:
        live_score = check_liveness(face)
        emb = get_embedding(face)

        similarity = cosine_similarity(stored_embedding, emb)

        if live_score > LIVENESS_THRESHOLD and similarity > COSINE_THRESHOLD:
            status = "✅ AUTHENTICATED"
        else:
            status = "❌ ACCESS DENIED"

        cv2.putText(frame, status, (30,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Authentication", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
