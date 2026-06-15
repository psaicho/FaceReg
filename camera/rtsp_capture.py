from __future__ import annotations


class CameraError(RuntimeError):
    pass


class CameraCapture:
    def __init__(self, source: str | int = 0) -> None:
        self.source = source

    def capture_frame(self) -> object:
        try:
            import cv2  # type: ignore
        except ModuleNotFoundError as exc:
            raise CameraError("OpenCV is not installed. Install opencv-python to use camera capture.") from exc

        capture = cv2.VideoCapture(self.source)
        try:
            if not capture.isOpened():
                raise CameraError(f"Cannot open camera source: {self.source}")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise CameraError("Cannot read frame from camera.")
            return frame
        finally:
            capture.release()
