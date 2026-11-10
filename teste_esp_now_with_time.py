import os
import sys
import time

import numpy as np
import serial

# ---------- Configuration ----------
PORT_1 = "COM10"   # ESP32 #1: MNIST image -> (13, 13, 32)
PORT_3 = "COM5"    # ESP32 #3: (5, 5, 64) -> 10 outputs

BAUD_RATE = 115200
NUM_IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

ESP3_OUTPUT_BYTES = 10              # 10 classes


# ---------- Read exactly N bytes ----------
def read_exactly(ser, num_bytes):
    data = bytearray()

    while len(data) < num_bytes:
        chunk = ser.read(num_bytes - len(data))

        if not chunk:
            raise TimeoutError(
                f"{ser.port}: expected {num_bytes} bytes, "
                f"received {len(data)}"
            )

        data.extend(chunk)

    return bytes(data)


# ---------- Load MNIST ----------
try:
    import tensorflow as tf
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
except ImportError:
    # No TensorFlow installed: read the copy Keras cached on disk.
    d = np.load(os.path.expanduser("~/.keras/datasets/mnist.npz"))
    x_test, y_test = d["x_test"], d["y_test"]

correct = 0
results = []
times = []          # seconds per inference

# ---------- Connect to the first and last ESP32 ----------
with (
    serial.Serial(PORT_1, BAUD_RATE, timeout=25) as esp1,
    serial.Serial(PORT_3, BAUD_RATE, timeout=25) as esp3
):

    # Allow the ESP32s to initialize after opening serial ports.
    time.sleep(2)

    esp1.reset_input_buffer()
    esp3.reset_input_buffer()

    for i in range(NUM_IMAGES):

        # =========================================
        # STEP 1: Send MNIST image to ESP32 #1
        # =========================================
        input_data = x_test[i].astype(np.uint8)

        print(f"True label: {y_test[i]}")

        esp3.reset_input_buffer()

        t_start = time.perf_counter()          # <-- timer starts
        esp1.write(input_data.tobytes())
        esp1.flush()

        # =========================================
        # STEP 2: Wait for the 10 final outputs from ESP32 #3
        # =========================================
        output3_bytes = read_exactly(esp3, ESP3_OUTPUT_BYTES)
        elapsed = time.perf_counter() - t_start  # <-- timer stops
        times.append(elapsed)

        # Interpret final 10 output values as signed INT8.
        output3 = np.frombuffer(output3_bytes, dtype=np.int8).copy()

        # =========================================
        # STEP 3: Compare prediction with true label
        # =========================================
        predicted_label = int(np.argmax(output3))
        true_label = int(y_test[i])

        is_correct = predicted_label == true_label

        if is_correct:
            correct += 1

        results.append({
            "image": i + 1,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "correct": is_correct,
            "time_s": elapsed,
        })

        print(f"Final outputs: {output3.tolist()}")
        print(f"Predicted label: {predicted_label}")
        print(f"Correct: {'YES' if is_correct else 'NO'}")
        print(f"Inference time: {elapsed * 1000:.1f} ms")
        print("-" * 50)


# ---------- Final accuracy and timing ----------
accuracy = correct / NUM_IMAGES * 100
t = np.array(times) * 1000      # milliseconds

print("\n========== FINAL RESULTS ==========")
print(f"Images tested: {NUM_IMAGES}")
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {NUM_IMAGES - correct}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Average time per inference: {t.mean():.1f} ms")
print(f"Median: {np.median(t):.1f} ms   Min: {t.min():.1f} ms   "
      f"Max: {t.max():.1f} ms   Std: {t.std():.1f} ms")
print(f"Total time: {t.sum() / 1000:.1f} s")

# ---------- Save results ----------
with open("esp32_sequential_results.txt", "w", encoding="utf-8") as f:
    f.write("Image | True Label | Prediction | Correct | Time (ms)\n")

    for r in results:
        f.write(
            f"{r['image']} | {r['true_label']} | "
            f"{r['predicted_label']} | {r['correct']} | "
            f"{r['time_s'] * 1000:.1f}\n"
        )

    f.write(f"\nAccuracy: {accuracy:.2f}%\n")
    f.write(f"Average time per inference: {t.mean():.1f} ms\n")

print("Results saved to esp32_sequential_results.txt")
