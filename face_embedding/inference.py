import tensorflow as tf
import numpy as np
from config import FACE_MODEL_PATH
from utils.preprocessing import preprocess_face
from config import EMBEDDING_IMG_SIZE
from .mobilenetv3_model import build_embedding_model

# Built correctly to avoid Keras 3 loading issues with positional arguments (e.g. 3.0)
model = build_embedding_model()
model.load_weights(FACE_MODEL_PATH)

def get_embedding(face):
    face = preprocess_face(face, EMBEDDING_IMG_SIZE)
    emb = model.predict(face, verbose=0)
    return emb[0] / np.linalg.norm(emb[0])
