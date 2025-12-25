# face_embedding/arcface_loss.py

import tensorflow as tf
import math

class ArcFaceLoss(tf.keras.losses.Loss):
    def __init__(self, num_classes, margin=0.5, scale=64):
        super().__init__()
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        cosine = tf.clip_by_value(y_pred, -1.0, 1.0)

        theta = tf.acos(cosine)
        target_logits = tf.cos(theta + self.margin)

        one_hot = tf.one_hot(y_true, depth=self.num_classes)
        output = one_hot * target_logits + (1 - one_hot) * cosine
        output *= self.scale

        return tf.keras.losses.sparse_categorical_crossentropy(
            y_true, output, from_logits=True
        )
