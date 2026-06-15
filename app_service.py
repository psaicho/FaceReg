from __future__ import annotations

from camera.rtsp_capture import CameraCapture, CameraError
from database.repository import Repository
from face_recognition_mvp.config import AppConfig, Thresholds, load_config
from recognition.face_recognizer import FaceRecognitionError, FaceRecognizer
from recognition.matcher import IdentificationResult, MatchResult, cosine_similarity, match_embedding


class FaceRecognitionService:
    DUPLICATE_CHECK_THRESHOLD = 0.10

    def __init__(
        self,
        config: AppConfig | None = None,
        repository: Repository | None = None,
        recognizer: FaceRecognizer | None = None,
    ) -> None:
        self.config = config or load_config()
        self.repository = repository or Repository(self.config.database_path)
        self.recognizer = recognizer or FaceRecognizer()

    def register_user_from_image(
        self,
        first_name: str,
        last_name: str,
        image_path: str,
        quality_score: float = 1.0,
    ) -> int:
        embeddings = self._registration_embeddings(image_path)
        if not embeddings:
            raise FaceRecognitionError("Nie udało się utworzyć wzorca twarzy dla tego zdjęcia.")

        user_id = self.repository.create_user(
            first_name=first_name,
            last_name=last_name,
            embedding=embeddings[0],
            model_version=f"{self.config.model_version}:primary",
            quality_score=quality_score,
        )
        for embedding in embeddings[1:]:
            self.repository.add_face_template(
                user_id=user_id,
                embedding=embedding,
                model_version=f"{self.config.model_version}:relaxed",
                quality_score=max(0.5, quality_score - 0.1),
            )
        return user_id

    def add_templates_to_user_from_image(
        self,
        user_id: int,
        image_path: str,
        quality_score: float = 1.0,
    ) -> int:
        embeddings = self._registration_embeddings(image_path)
        if not embeddings:
            raise FaceRecognitionError("Nie udało się utworzyć wzorca twarzy dla tego zdjęcia.")

        added = 0
        for index, embedding in enumerate(embeddings):
            self.repository.add_face_template(
                user_id=user_id,
                embedding=embedding,
                model_version=f"{self.config.model_version}:extra-{index + 1}",
                quality_score=max(0.5, quality_score - (index * 0.1)),
            )
            added += 1
        return added

    def nearest_existing_user_for_image(self, image_path: str) -> MatchResult:
        templates = self.repository.active_templates()
        if not templates:
            return MatchResult(IdentificationResult.REJECTED, "D", 0.0)

        embeddings = self._registration_embeddings(image_path)
        if not embeddings:
            raise FaceRecognitionError("Nie udało się utworzyć wzorca twarzy dla tego zdjęcia.")

        duplicate_thresholds = Thresholds(
            recognized=self.DUPLICATE_CHECK_THRESHOLD,
            low_confidence=self.DUPLICATE_CHECK_THRESHOLD,
            uncertain=self.DUPLICATE_CHECK_THRESHOLD,
        )
        best = MatchResult(IdentificationResult.REJECTED, "D", 0.0)
        for embedding in embeddings:
            result = match_embedding(embedding, templates, duplicate_thresholds)
            if result.similarity_score > best.similarity_score:
                best = result
        return best

    def _registration_embeddings(self, image_path: str) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for kwargs in (
            {"allow_no_face_fallback": False, "enforce_detection": True},
            {"enforce_detection": False},
        ):
            try:
                embedding = self.recognizer.embedding_from_image_path(image_path, **kwargs)
            except FaceRecognitionError:
                continue
            if not any(cosine_similarity(embedding, existing) > 0.999 for existing in embeddings):
                embeddings.append(embedding)
        return embeddings

    def identify_image(self, image_path: str, ip_address: str | None = None) -> MatchResult:
        templates = self.repository.active_templates()
        try:
            embedding = self.recognizer.embedding_from_image_path(image_path)
            result = match_embedding(embedding, templates, self.config.thresholds)
        except FaceRecognitionError:
            result = MatchResult(IdentificationResult.NO_FACE, "N", 0.0)

        if result.result != IdentificationResult.RECOGNIZED:
            try:
                fallback_embedding = self.recognizer.embedding_from_image_path(
                    image_path,
                    enforce_detection=False,
                )
                fallback_result = match_embedding(fallback_embedding, templates, self.config.thresholds)
                if fallback_result.similarity_score > result.similarity_score:
                    result = fallback_result
            except FaceRecognitionError:
                pass

        self.repository.log_attempt(result, camera_id=self.config.camera_id, ip_address=ip_address)
        return result

    def identify_camera_frame(self, ip_address: str | None = None) -> MatchResult:
        result, _ = self.identify_camera_frame_with_preview(ip_address=ip_address)
        return result

    def identify_camera_frame_with_preview(self, ip_address: str | None = None) -> tuple[MatchResult, bytes | None]:
        try:
            frame = CameraCapture(self.config.camera_source).capture_frame()
        except CameraError:
            self.repository.log_simple_attempt(
                IdentificationResult.ERROR_CAMERA,
                camera_id=self.config.camera_id,
                confidence_tier="E",
                ip_address=ip_address,
            )
            return MatchResult(IdentificationResult.ERROR_CAMERA, "E", 0.0), None

        preview = self._frame_to_jpeg(frame)

        try:
            embedding = self.recognizer.embedding_from_frame(frame)
            result = match_embedding(embedding, self.repository.active_templates(), self.config.thresholds)
        except FaceRecognitionError:
            self.repository.log_simple_attempt(
                IdentificationResult.ERROR_IDENTIFICATION,
                camera_id=self.config.camera_id,
                confidence_tier="E",
                ip_address=ip_address,
            )
            return MatchResult(IdentificationResult.ERROR_IDENTIFICATION, "E", 0.0), preview

        self.repository.log_attempt(result, camera_id=self.config.camera_id, ip_address=ip_address)
        return result, preview

    @staticmethod
    def _frame_to_jpeg(frame: object) -> bytes | None:
        try:
            import cv2  # type: ignore

            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                return None
            return bytes(encoded)
        except Exception:
            return None
