import tensorflow as tf
from config import LIVENESS_MODEL_PATH, LIVENESS_IMG_SIZE
from utils.preprocessing import preprocess_face
from .mobilenetv2_model import build_liveness_model

# Built correctly to avoid potential Keras 3 loading issues
model = build_liveness_model()
model.load_weights(LIVENESS_MODEL_PATH)

def check_liveness(face):
    face = preprocess_face(face, LIVENESS_IMG_SIZE)
    score = model.predict(face, verbose=0)[0][0]
    return score
