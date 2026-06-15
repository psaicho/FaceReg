import unittest

from database.repository import Repository
from recognition.matcher import IdentificationResult, MatchResult


class RepositoryTest(unittest.TestCase):
    def test_user_template_cascade_delete(self):
        with self.subTest("cascade delete"):
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as temp_dir:
                repository = Repository(Path(temp_dir) / "test.sqlite3")
                user_id = repository.create_user("Jan", "Kowalski", [1.0, 0.0], "test")

                self.assertEqual(len(repository.active_templates()), 1)
                repository.delete_user(user_id)
                self.assertEqual(repository.active_templates(), [])

    def test_audit_log_is_written(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            repository = Repository(Path(temp_dir) / "test.sqlite3")
            result = MatchResult(IdentificationResult.REJECTED, "D", 0.2)

            history_id = repository.log_attempt(result, camera_id="test-camera")

            rows = repository.history()
            self.assertEqual(history_id, 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["result"], IdentificationResult.REJECTED.value)

    def test_template_counts_include_extra_templates(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            repository = Repository(Path(temp_dir) / "test.sqlite3")
            user_id = repository.create_user("Anna", "Nowak", [1.0, 0.0], "test")
            repository.add_face_template(user_id, [0.9, 0.1], "test-extra")

            self.assertEqual(repository.template_counts_by_user()[user_id], 2)


if __name__ == "__main__":
    unittest.main()
