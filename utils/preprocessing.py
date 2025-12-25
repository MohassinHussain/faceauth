import cv2
import numpy as np

def preprocess_face(face, size):
    # Convert BGR (OpenCV default) to RGB (Model default)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, size)
    face = face.astype("float32") / 255.0
    return np.expand_dims(face, axis=0)
