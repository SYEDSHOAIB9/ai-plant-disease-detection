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


def preprocess_with_stages(pil_image: Image.Image) -> tuple[np.ndarray, dict]:
    batch_tensor, denoised = preprocess_pil_image(pil_image)

    # Original resized cleanly for side-by-side comparison
    orig_224 = cv2.resize(np.array(pil_image.convert("RGB")), IMG_SIZE, interpolation=cv2.INTER_AREA)

    # CLAHE contrast-enhanced view (makes faint leaf lesions pop visually; NOT fed into CNN)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    contrast_rgb = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    stages = {
        "original": orig_224,
        "denoised": denoised,
        "contrast": contrast_rgb,
    }
    return batch_tensor, stages


def assess_image_quality(pil_image: Image.Image) -> dict:
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(cv2.resize(rgb, (224, 224)), cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues = []
    if brightness < 55:
        issues.append("Image looks dark; natural daylight improves accuracy.")
    elif brightness > 215:
        issues.append("Image looks overexposed; avoid direct flash glare.")

    if sharpness < 60:
        issues.append("Image appears slightly blurry; hold camera steady close to the leaf.")

    status = "Good" if not issues else "Fair"
    return {
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "status": status,
        "issues": issues,
    }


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
