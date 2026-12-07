"""Download the official Pose Landmarker Lite model once, before running."""

from pathlib import Path
import shutil
from urllib.request import urlopen
import zipfile

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def download_model() -> Path:
    """Download to a temporary file so an interrupted transfer is never reused."""
    if MODEL_PATH.is_file() and zipfile.is_zipfile(MODEL_PATH):
        print(f"Model already available: {MODEL_PATH}")
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".part")
    print(f"Downloading Pose Landmarker Lite (~6 MB) from Google:\n{MODEL_URL}")
    try:
        with urlopen(MODEL_URL, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                shutil.copyfileobj(response, destination)
        # Official .task bundles contain the detector and landmark TFLite models.
        with zipfile.ZipFile(temporary_path) as bundle:
            expected = {"pose_detector.tflite", "pose_landmarks_detector.tflite"}
            if not expected.issubset(bundle.namelist()) or bundle.testzip() is not None:
                raise ValueError("Downloaded model bundle is incomplete or invalid.")
        temporary_path.replace(MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Model saved: {MODEL_PATH}")
    return MODEL_PATH


if __name__ == "__main__":
    try:
        download_model()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Model download failed: {error}. Check your connection and retry.")
