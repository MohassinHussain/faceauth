# Thresholds
COSINE_THRESHOLD = 0.6
LIVENESS_THRESHOLD = 0.2

# Image sizes
EMBEDDING_IMG_SIZE = (112, 112)
LIVENESS_IMG_SIZE = (128, 128)

# Paths
FACE_MODEL_PATH = "models/face_embedding_model.h5"
LIVENESS_MODEL_PATH = "models/liveness_model.h5"
EMBEDDING_DB = "models/user_embedding.npy"
MODE = "register"  # change to "auth" after enrollment

