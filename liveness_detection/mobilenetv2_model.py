import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

def build_liveness_model():
    base = MobileNetV2(
        input_shape=(128,128,3),
        include_top=False,
        weights='imagenet'
    )

    x = GlobalAveragePooling2D()(base.output)
    output = Dense(1, activation='sigmoid')(x)

    return Model(inputs=base.input, outputs=output)
