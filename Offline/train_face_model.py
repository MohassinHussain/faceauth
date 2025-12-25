# Offline/train_face_model.py

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tensorflow as tf
from face_embedding.mobilenetv3_model import build_embedding_model
from face_embedding.arcface_loss import ArcFaceLoss

NUM_CLASSES = 1000   # adjust based on dataset
EPOCHS = 10
BATCH_SIZE = 32

MODEL_PATH = "models/face_embedding_model.h5"

# Dummy dataset (replace with CASIA / VGGFace2 loader)
def dummy_dataset():
    x = tf.random.normal((BATCH_SIZE, 112, 112, 3))
    y = tf.random.uniform((BATCH_SIZE,), maxval=NUM_CLASSES, dtype=tf.int32)
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(BATCH_SIZE)

train_ds = dummy_dataset()

model = build_embedding_model()

arcface_loss = ArcFaceLoss(num_classes=NUM_CLASSES)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=arcface_loss
)

model.fit(train_ds, epochs=EPOCHS)
model.save(MODEL_PATH)

print(f"✅ Trained face embedding model saved at {MODEL_PATH}")
