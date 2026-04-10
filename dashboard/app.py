import os
import csv
import sys
import time
from pathlib import Path
from collections import Counter
from typing import Optional

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

try:
    import av
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
except Exception:
    av = None
    webrtc_streamer = None
    WebRtcMode = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_detection import detect_faces
from utils.preprocessing import preprocess_face, load_class_names


@st.cache_resource
def load_model(model_dir: str):
    model_path = os.path.join(model_dir, "emotion_model.h5")
    model = tf.keras.models.load_model(model_path)
    labels = load_class_names(model_dir)
    return model, labels


def predict_emotion(model, labels, frame):
    face_input = preprocess_face(frame)
    preds = model.predict(face_input, verbose=0)[0]
    idx = int(np.argmax(preds))
    return labels[idx], float(preds[idx]), preds


def render_probabilities(labels, probs):
    st.bar_chart({label.capitalize(): float(prob) for label, prob in zip(labels, probs)})


def render_statistics(results_dir: str):
    if not os.path.isdir(results_dir):
        st.warning("Results directory not found.")
        return

    st.subheader("Training And Evaluation Results")

    curves_path = os.path.join(results_dir, "training_curves.png")
    if os.path.isfile(curves_path):
        st.image(curves_path, caption="Training Curves")
    else:
        st.info("training_curves.png not found yet.")

    report_files = sorted(
        [f for f in os.listdir(results_dir) if f.startswith("classification_report_") and f.endswith(".txt")]
    )

    eval_suffix: Optional[str] = None
    if report_files:
        latest_report = report_files[-1]
        eval_suffix = latest_report.replace("classification_report_", "").replace(".txt", "")
        report_path = os.path.join(results_dir, latest_report)
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()

        st.markdown(f"**Classification Report ({eval_suffix})**")
        st.text(report_text)
    else:
        st.info("No classification report found in results/.")

    if eval_suffix is not None:
        cm_path = os.path.join(results_dir, f"confusion_matrix_{eval_suffix}.png")
        if os.path.isfile(cm_path):
            st.image(cm_path, caption=f"Confusion Matrix ({eval_suffix})")

    st.subheader("Prediction Distribution")
    stats_files = [f for f in os.listdir(results_dir) if f.startswith("predictions_") and f.endswith(".csv")]
    if not stats_files:
        st.info("No prediction files found in results/. Train and evaluate the model first.")
        return

    latest_file = sorted(stats_files)[-1]
    path = os.path.join(results_dir, latest_file)

    counts = Counter()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row["pred_label"].capitalize()] += 1

    if counts:
        st.bar_chart(dict(counts))
    else:
        st.info("No predictions available for statistics.")


def run_webcam(model, labels):
    if webrtc_streamer is None or av is None or WebRtcMode is None:
        st.error("Live webcam mode requires streamlit-webrtc. Install dependencies and restart the app.")
        return

    st.write("Live webcam mode is running. Allow camera permission in your browser.")
    fps_state = {"prev": time.time(), "fps": 0.0}

    def video_frame_callback(frame):
        img = frame.to_ndarray(format="bgr24")

        # Mirror for natural selfie behavior.
        img = cv2.flip(img, 1)
        faces = detect_faces(img)

        best_probs = None
        best_text = "No face"

        for (x, y, w, h) in faces:
            face_roi = img[y : y + h, x : x + w]
            label, confidence, probs = predict_emotion(model, labels, face_roi)
            text = f"{label.capitalize()} ({confidence * 100:.0f}%)"
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if best_probs is None or confidence > float(np.max(best_probs)):
                best_probs = probs
                best_text = text

        now = time.time()
        fps_state["fps"] = 1.0 / (now - fps_state["prev"] + 1e-6)
        fps_state["prev"] = now
        cv2.putText(img, f"FPS: {fps_state['fps']:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if best_probs is not None:
            st.session_state["live_best_text"] = best_text
            st.session_state["live_best_probs"] = [float(x) for x in best_probs]

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    webrtc_streamer(
        key="emotion-live",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": True, "audio": False},
        video_frame_callback=video_frame_callback,
        async_processing=True,
    )

    if "live_best_text" in st.session_state:
        st.subheader(f"Latest Prediction: {st.session_state['live_best_text']}")
    if "live_best_probs" in st.session_state:
        render_probabilities(labels, st.session_state["live_best_probs"])


@st.cache_data(show_spinner=False)
def compute_detectability_stats(data_dir: str, max_per_class: int) -> dict:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    root = Path(data_dir)
    if not root.is_dir():
        return {}

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    result = {}

    for class_dir in class_dirs:
        images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
        if max_per_class > 0:
            images = images[:max_per_class]

        total = len(images)
        detected = 0
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if len(detect_faces(img)) > 0:
                detected += 1

        ratio = (detected / total * 100.0) if total > 0 else 0.0
        result[class_dir.name] = {
            "total": total,
            "detected": detected,
            "ratio": ratio,
        }

    return result


def render_detectability_section():
    st.subheader("Face Detectability On Dataset")
    data_dir = st.text_input("Dataset folder for detectability stats", "data/processed_data")
    max_per_class = st.number_input(
        "Max images per class (0 = all)",
        min_value=0,
        max_value=20000,
        value=2000,
        step=100,
    )

    if st.button("Compute detectability stats"):
        with st.spinner("Scanning dataset and running face detection..."):
            stats = compute_detectability_stats(data_dir, int(max_per_class))

        if not stats:
            st.warning("Dataset folder not found or empty.")
            return

        rows = []
        bar_data = {}
        for emotion, info in stats.items():
            rows.append(
                {
                    "emotion": emotion.capitalize(),
                    "total_images": info["total"],
                    "detected_faces": info["detected"],
                    "detect_rate_percent": round(info["ratio"], 2),
                }
            )
            bar_data[emotion.capitalize()] = info["ratio"]

        st.dataframe(rows, use_container_width=True)
        st.bar_chart(bar_data)


def main() -> None:
    st.set_page_config(page_title="FER2013 Emotion Recognition", layout="wide")
    st.title("FER2013 Emotion Recognition Dashboard")

    model_dir = st.sidebar.text_input("Model directory", "models")
    results_dir = st.sidebar.text_input("Results directory", "results")

    if not os.path.isdir(model_dir):
        st.warning("Model directory not found. Train the model first.")
        return

    model, labels = load_model(model_dir)

    mode = st.sidebar.radio("Mode", ["Upload Image", "Webcam", "Statistics"])

    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        if uploaded:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            if image is None:
                st.error("Could not read the uploaded image.")
                return

            faces = detect_faces(image)
            if len(faces) == 0:
                st.warning("No face detected in the image.")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), channels="RGB")
                return

            x, y, w, h = faces[0]
            face_roi = image[y : y + h, x : x + w]
            label, confidence, probs = predict_emotion(model, labels, face_roi)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), channels="RGB")
            st.subheader(f"Prediction: {label.capitalize()} ({confidence * 100:.0f}%)")
            render_probabilities(labels, probs)

    elif mode == "Webcam":
        st.info("Webcam live mode runs continuously in browser via WebRTC.")
        run_webcam(model, labels)

    elif mode == "Statistics":
        render_statistics(results_dir)
        render_detectability_section()


if __name__ == "__main__":
    main()
