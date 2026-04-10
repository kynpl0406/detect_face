import cv2
import tempfile
from pathlib import Path
from typing import List, Tuple


def _load_face_cascade() -> cv2.CascadeClassifier:
    """Load Haar cascade with a Unicode-safe fallback path on Windows."""
    cv2_data = getattr(cv2, "data", None)
    default_path = ""
    if cv2_data is not None:
        default_path = str(Path(cv2_data.haarcascades) / "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(default_path) if default_path else cv2.CascadeClassifier()
    if not cascade.empty():
        return cascade

    # Some Windows/OpenCV builds fail to open Unicode paths. Copy to temp ASCII path.
    package_xml = Path(cv2.__file__).resolve().parent / "data" / "haarcascade_frontalface_default.xml"
    if not package_xml.is_file():
        raise FileNotFoundError("Could not find haarcascade_frontalface_default.xml in cv2 package data.")

    temp_xml = Path(tempfile.gettempdir()) / "haarcascade_frontalface_default.xml"
    if not temp_xml.is_file():
        with open(package_xml, "rb") as src, open(temp_xml, "wb") as dst:
            dst.write(src.read())

    cascade = cv2.CascadeClassifier(str(temp_xml))
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade classifier from fallback path.")
    return cascade


_FACE_CASCADE = _load_face_cascade()


def detect_faces(
    frame,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (30, 30),
) -> List[Tuple[int, int, int, int]]:
    """Detect faces in a BGR frame and return bounding boxes."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    return [(int(face[0]), int(face[1]), int(face[2]), int(face[3])) for face in faces]
