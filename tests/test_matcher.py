import unittest

from face_recognition_mvp.config import Thresholds
from recognition.matcher import (
    IdentificationResult,
    MatchCandidate,
    classify_similarity,
    cosine_similarity,
    match_embedding,
)


class MatcherTest(unittest.TestCase):
    def test_cosine_similarity_identical_vectors(self):
        self.assertEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_threshold_classification(self):
        thresholds = Thresholds()
        self.assertEqual(classify_similarity(0.45, thresholds), (IdentificationResult.RECOGNIZED, "A"))
        self.assertEqual(classify_similarity(0.30, thresholds), (IdentificationResult.LOW_CONFIDENCE, "B"))
        self.assertEqual(classify_similarity(0.18, thresholds), (IdentificationResult.UNCERTAIN, "C"))
        self.assertEqual(classify_similarity(0.17, thresholds), (IdentificationResult.REJECTED, "D"))

    def test_rejected_result_keeps_nearest_candidate_name(self):
        result = match_embedding(
            [1.0, 0.0],
            [MatchCandidate(1, 10, "Jan", "Kowalski", [0.0, 1.0])],
            Thresholds(),
        )

        self.assertEqual(result.result, IdentificationResult.REJECTED)
        self.assertIsNone(result.user_id)
        self.assertEqual(result.nearest_user_id, 10)
        self.assertEqual(result.display_name, "Jan Kowalski")


if __name__ == "__main__":
    unittest.main()
