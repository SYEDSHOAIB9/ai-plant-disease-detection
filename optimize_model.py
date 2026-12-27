import json
import os
import time
import numpy as np
import tensorflow as tf

MODEL_PATH = os.path.join("models", "plant_disease_mobilenetv2.keras")
TFLITE_PATH = os.path.join("models", "plant_disease_mobilenetv2.tflite")
BENCH_PATH = os.path.join("models", "benchmark.json")


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}")
        return

    print("Loading Keras model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    keras_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)

    dummy = np.random.uniform(-1, 1, size=(1, 224, 224, 3)).astype(np.float32)
    # Warmup
    for _ in range(2):
        _ = model(dummy, training=False)

    t0 = time.perf_counter()
    runs = 10
    for _ in range(runs):
        _ = model(dummy, training=False)
    keras_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    results = {
        "keras_size_mb": round(keras_mb, 2),
        "keras_latency_ms": round(keras_ms, 1),
        "tflite_available": False,
        "parameters": int(model.count_params()),
    }

    try:
        print("Converting to quantized TFLite model (Float16)...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()

        with open(TFLITE_PATH, "wb") as f:
            f.write(tflite_model)

        tflite_mb = os.path.getsize(TFLITE_PATH) / (1024 * 1024)
        interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        for _ in range(2):
            interpreter.set_tensor(in_idx, dummy)
            interpreter.invoke()
            _ = interpreter.get_tensor(out_idx)

        t1 = time.perf_counter()
        for _ in range(runs):
            interpreter.set_tensor(in_idx, dummy)
            interpreter.invoke()
            _ = interpreter.get_tensor(out_idx)
        tflite_ms = ((time.perf_counter() - t1) / runs) * 1000.0

        results.update({
            "tflite_available": True,
            "tflite_size_mb": round(tflite_mb, 2),
            "tflite_latency_ms": round(tflite_ms, 1),
            "size_reduction_pct": round((1 - tflite_mb / keras_mb) * 100, 1),
        })
        print(f"TFLite saved: {TFLITE_PATH} ({tflite_mb:.2f} MB vs {keras_mb:.2f} MB Keras)")
    except Exception as e:
        print(f"TFLite conversion skipped: {e}")

    with open(BENCH_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print("Benchmark saved:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
