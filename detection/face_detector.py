from __future__ import annotations


class FaceDetector:
    def has_face(self, image_path: str) -> bool:
        try:
            import cv2  # type: ignore

            image = cv2.imread(image_path)
            if image is None:
                return False
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            return len(faces) > 0
        except ModuleNotFoundError:
            return True
