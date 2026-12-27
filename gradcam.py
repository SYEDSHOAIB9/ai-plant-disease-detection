import cv2
import numpy as np
import tensorflow as tf

COLORMAPS = {
    "TURBO": cv2.COLORMAP_TURBO,
    "JET": cv2.COLORMAP_JET,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
}


def build_grad_model(
    model: tf.keras.Model,
    last_conv_layer_name: str = "out_relu",
) -> tuple[tf.keras.Model | None, str | None]:
    target_layer = None
    try:
        target_layer = model.get_layer(last_conv_layer_name)
    except ValueError:
        for layer in reversed(model.layers):
            try:
                shape = layer.output.shape
                if len(shape) == 4:
                    target_layer = layer
                    break
            except Exception:
                continue

    if target_layer is None:
        return None, None

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )
    return grad_model, target_layer.name


def predict_and_gradcam(
    img_array: np.ndarray,
    grad_model: tf.keras.Model,
    pred_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Single forward + backward pass returning probabilities, heatmap, and top class index."""
    tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tensor, training=False)
        probs = predictions[0]
        if pred_index is None:
            pred_index = int(tf.argmax(probs).numpy())
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return probs.numpy(), heatmap.numpy(), pred_index


def make_heatmap_rgb(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    colormap_name: str = "TURBO",
) -> np.ndarray:
    cmap = COLORMAPS.get(colormap_name, cv2.COLORMAP_TURBO)
    heatmap_resized = cv2.resize(heatmap, (rgb_image.shape[1], rgb_image.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, cmap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def overlay_gradcam(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "TURBO",
) -> np.ndarray:
    colored = make_heatmap_rgb(rgb_image, heatmap, colormap_name=colormap_name)
    return cv2.addWeighted(rgb_image, 1.0 - alpha, colored, alpha, 0)


def create_hotspot_view(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    threshold: float = 0.50,
) -> tuple[np.ndarray, float]:
    """Highlight high-attention zones with crisp contours and compute focus share %."""
    h_resized = cv2.resize(heatmap, (rgb_image.shape[1], rgb_image.shape[0]))
    mask = (h_resized >= threshold).astype(np.uint8)
    focus_pct = float(np.mean(mask) * 100.0)

    dimmed = (rgb_image.astype(np.float32) * 0.40).astype(np.uint8)
    output = dimmed.copy()
    output[mask == 1] = rgb_image[mask == 1]

    contours, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (255, 87, 34), 2)
    return output, round(focus_pct, 1)
