import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)


def preprocess_pil_image(pil_image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    rgb_img = pil_image.convert("RGB")
    img_np = np.array(rgb_img)
    resized = cv2.resize(img_np, IMG_SIZE, interpolation=cv2.INTER_AREA)
    denoised = cv2.GaussianBlur(resized, (3, 3), 0)
    normalized = tf.keras.applications.mobilenet_v2.preprocess_input(
        denoised.astype(np.float32)
    )
    batch_tensor = np.expand_dims(normalized, axis=0)
    return batch_tensor, denoised


def build_data_augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomBrightness(0.2),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )
