import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import Dense, BatchNormalization
from tensorflow.keras.models import Model

def build_embedding_model():
    base = MobileNetV3Small(
        input_shape=(112,112,3),
        include_top=False,
        pooling='avg',
        weights='imagenet'
    )

    x = BatchNormalization()(base.output)
    embeddings = Dense(128, activation=None)(x)

    return Model(inputs=base.input, outputs=embeddings)
