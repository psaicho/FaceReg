from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Sequence


class FaceRecognitionError(RuntimeError):
    pass


_DEEPFACE_LOCK = threading.Lock()


class FaceRecognizer:
    """ArcFace adapter with a deterministic fallback for offline MVP tests."""

    def __init__(self, model_name: str = "ArcFace", detector_backend: str = "opencv") -> None:
        self.model_name = model_name
        self.detector_backend = detector_backend

    def embedding_from_image_path(
        self,
        image_path: str | Path,
        allow_no_face_fallback: bool = False,
        enforce_detection: bool = True,
    ) -> list[float]:
        path = Path(image_path)
        if not path.exists():
            raise FaceRecognitionError(f"Image does not exist: {path}")
        try:
            configure_deepface_home()
            from deepface import DeepFace  # type: ignore

            with _DEEPFACE_LOCK:
                if not enforce_detection:
                    representations = self._represent(DeepFace, path, enforce_detection=False)
                else:
                    try:
                        representations = self._represent(DeepFace, path, enforce_detection=True)
                    except Exception:
                        if not allow_no_face_fallback:
                            raise
                        representations = self._represent(DeepFace, path, enforce_detection=False)
            embedding = representations[0]["embedding"]
            return [float(value) for value in embedding]
        except ModuleNotFoundError:
            return self._fallback_embedding(path.read_bytes())
        except Exception as exc:
            raise FaceRecognitionError(str(exc)) from exc

    def embedding_from_frame(self, frame: object) -> list[float]:
        try:
            configure_deepface_home()
            import cv2  # type: ignore
            from deepface import DeepFace  # type: ignore

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with _DEEPFACE_LOCK:
                representations = DeepFace.represent(
                    img_path=rgb_frame,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=True,
                )
            return [float(value) for value in representations[0]["embedding"]]
        except ModuleNotFoundError as exc:
            raise FaceRecognitionError(
                "DeepFace/OpenCV are not installed. Install project dependencies to use camera recognition."
            ) from exc
        except Exception as exc:
            raise FaceRecognitionError(str(exc)) from exc

    @staticmethod
    def _fallback_embedding(payload: bytes, dimensions: int = 512) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < dimensions:
            digest = hashlib.sha256(payload + counter.to_bytes(4, "big")).digest()
            values.extend((byte / 127.5) - 1.0 for byte in digest)
            counter += 1
        return values[:dimensions]

    def _represent(self, deepface: object, path: Path, enforce_detection: bool) -> list[dict[str, object]]:
        return deepface.represent(
            img_path=str(path),
            model_name=self.model_name,
            detector_backend=self.detector_backend,
            enforce_detection=enforce_detection,
        )


def normalize_embedding(embedding: Sequence[float]) -> list[float]:
    return [float(value) for value in embedding]


def configure_deepface_home() -> None:
    deepface_home = Path("data/deepface").resolve()
    deepface_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("DEEPFACE_HOME", str(deepface_home))
    os.environ.setdefault("DEEPFACE_LOG_LEVEL", "30")
