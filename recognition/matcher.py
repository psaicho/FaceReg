from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

from face_recognition_mvp.config import Thresholds


class IdentificationResult(str, Enum):
    RECOGNIZED = "RECOGNIZED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    UNCERTAIN = "UNCERTAIN"
    REJECTED = "REJECTED"
    NO_FACE = "NO_FACE"
    ERROR_CAMERA = "ERROR_CAMERA"
    ERROR_IDENTIFICATION = "ERROR_IDENTIFICATION"


@dataclass(frozen=True)
class MatchCandidate:
    template_id: int
    user_id: int
    first_name: str
    last_name: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class MatchResult:
    result: IdentificationResult
    confidence_tier: str
    similarity_score: float
    user_id: int | None = None
    first_name: str | None = None
    last_name: str | None = None
    nearest_user_id: int | None = None

    @property
    def display_name(self) -> str | None:
        if not self.first_name and not self.last_name:
            return None
        return f"{self.first_name or ''} {self.last_name or ''}".strip()


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embeddings must have the same dimensions.")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def classify_similarity(score: float, thresholds: Thresholds) -> tuple[IdentificationResult, str]:
    if score >= thresholds.recognized:
        return IdentificationResult.RECOGNIZED, "A"
    if score >= thresholds.low_confidence:
        return IdentificationResult.LOW_CONFIDENCE, "B"
    if score >= thresholds.uncertain:
        return IdentificationResult.UNCERTAIN, "C"
    return IdentificationResult.REJECTED, "D"


def match_embedding(
    probe_embedding: Sequence[float],
    candidates: Iterable[MatchCandidate],
    thresholds: Thresholds,
) -> MatchResult:
    best_candidate: MatchCandidate | None = None
    best_score = -1.0
    for candidate in candidates:
        score = cosine_similarity(probe_embedding, candidate.embedding)
        if score > best_score:
            best_score = score
            best_candidate = candidate

    if best_candidate is None:
        return MatchResult(IdentificationResult.REJECTED, "D", 0.0)

    result, tier = classify_similarity(best_score, thresholds)
    user_id = best_candidate.user_id if result != IdentificationResult.REJECTED else None
    return MatchResult(
        result=result,
        confidence_tier=tier,
        similarity_score=best_score,
        user_id=user_id,
        first_name=best_candidate.first_name,
        last_name=best_candidate.last_name,
        nearest_user_id=best_candidate.user_id,
    )
