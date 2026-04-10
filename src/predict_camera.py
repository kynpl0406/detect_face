import argparse
import time
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_detection import detect_faces
from utils.preprocessing import preprocess_face, load_class_names


def open_camera(preferred_index: int = 0):
    """Try preferred webcam index first, then fallback to common indices."""
    indices = [preferred_index] + [i for i in [0, 1, 2, 3] if i != preferred_index]
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap, idx
        cap.release()
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time webcam emotion recognition.")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model_path = f"{args.model_dir}/emotion_model.h5"
    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(args.model_dir)

    cap, used_camera = open_camera(args.camera)
    if cap is None:
        raise RuntimeError("Could not open webcam on indices 0-3. Check permissions and whether another app is using the camera.")

    print(f"Using webcam index: {used_camera}")
    print("Press 'q' in the OpenCV window to quit.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror camera view for a natural selfie-like preview.
        frame = cv2.flip(frame, 1)

        faces = detect_faces(frame)
        for (x, y, w, h) in faces:
            face_roi = frame[y : y + h, x : x + w]
            face_input = preprocess_face(face_roi)
            preds = model.predict(face_input, verbose=0)[0]
            idx = int(np.argmax(preds))
            confidence = float(preds[idx])
            label = class_names[idx].capitalize()

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            text = f"{label} ({confidence * 100:.0f}%)"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time + 1e-6)
        prev_time = current_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        try:
            cv2.imshow("Emotion Recognition", frame)
        except cv2.error as exc:
            cap.release()
            cv2.destroyAllWindows()
            raise RuntimeError("OpenCV GUI is unavailable. Try running this locally with desktop display enabled.") from exc

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
