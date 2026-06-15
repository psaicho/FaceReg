import tempfile
import unittest
from pathlib import Path

from app_service import FaceRecognitionService
from database.repository import Repository
from face_recognition_mvp.config import AppConfig
from recognition.matcher import IdentificationResult, MatchResult


class StaticRecognizer:
    def __init__(self, embedding):
        self.embedding = embedding

    def embedding_from_image_path(self, image_path, **kwargs):
        return self.embedding


class AppServiceTest(unittest.TestCase):
    def test_duplicate_check_returns_nearest_user_above_threshold(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repository = Repository(Path(temp_dir) / "test.sqlite3")
            user_id = repository.create_user("Jan", "Kowalski", [1.0, 0.0], "test")
            service = FaceRecognitionService(
                config=AppConfig(database_path=Path(temp_dir) / "test.sqlite3"),
                repository=repository,
                recognizer=StaticRecognizer([1.0, 0.0]),
            )

            result = service.nearest_existing_user_for_image("unused.jpg")

            self.assertEqual(result.result, IdentificationResult.RECOGNIZED)
            self.assertEqual(result.user_id, user_id)
            self.assertEqual(result.display_name, "Jan Kowalski")

    def test_camera_wrapper_returns_match_result_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = FaceRecognitionService(
                config=AppConfig(database_path=Path(temp_dir) / "test.sqlite3"),
                repository=Repository(Path(temp_dir) / "test.sqlite3"),
            )
            service.identify_camera_frame_with_preview = lambda ip_address=None: (
                MatchResult(IdentificationResult.ERROR_CAMERA, "E", 0.0),
                None,
            )

            result = service.identify_camera_frame()

            self.assertEqual(result.result, IdentificationResult.ERROR_CAMERA)


if __name__ == "__main__":
    unittest.main()
