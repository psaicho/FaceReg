from __future__ import annotations

import array
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from database.models import SCHEMA_SQL
from recognition.matcher import IdentificationResult, MatchCandidate, MatchResult


@dataclass(frozen=True)
class User:
    id: int
    first_name: str
    last_name: str
    is_active: bool
    created_at: str


class Repository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(SCHEMA_SQL)

    def create_user(
        self,
        first_name: str,
        last_name: str,
        embedding: Sequence[float],
        model_version: str,
        quality_score: float = 1.0,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO users(first_name, last_name) VALUES (?, ?)",
                (first_name.strip(), last_name.strip()),
            )
            user_id = int(cursor.lastrowid)
            connection.execute(
                """
                INSERT INTO face_templates(user_id, embedding, model_version, quality_score)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, serialize_embedding(embedding), model_version, quality_score),
            )
            return user_id

    def add_face_template(
        self,
        user_id: int,
        embedding: Sequence[float],
        model_version: str,
        quality_score: float = 1.0,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO face_templates(user_id, embedding, model_version, quality_score)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, serialize_embedding(embedding), model_version, quality_score),
            )
            return int(cursor.lastrowid)

    def list_users(self) -> list[User]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id, first_name, last_name, is_active, created_at FROM users ORDER BY id DESC"
            ).fetchall()
        return [
            User(
                id=int(row["id"]),
                first_name=str(row["first_name"]),
                last_name=str(row["last_name"]),
                is_active=bool(row["is_active"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def template_counts_by_user(self) -> dict[int, int]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT user_id, COUNT(*) AS count FROM face_templates GROUP BY user_id"
            ).fetchall()
        return {int(row["user_id"]): int(row["count"]) for row in rows}

    def delete_user(self, user_id: int) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def active_templates(self) -> list[MatchCandidate]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT ft.id AS template_id, u.id AS user_id, u.first_name, u.last_name, ft.embedding
                FROM face_templates ft
                JOIN users u ON u.id = ft.user_id
                WHERE u.is_active = 1
                """
            ).fetchall()
        return [
            MatchCandidate(
                template_id=int(row["template_id"]),
                user_id=int(row["user_id"]),
                first_name=str(row["first_name"]),
                last_name=str(row["last_name"]),
                embedding=deserialize_embedding(row["embedding"]),
            )
            for row in rows
        ]

    def log_attempt(
        self,
        match_result: MatchResult,
        camera_id: str,
        ip_address: str | None = None,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO identification_history(
                    user_id, result, confidence_tier, similarity_score, camera_id, ip_address
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    match_result.user_id,
                    match_result.result.value,
                    match_result.confidence_tier,
                    float(match_result.similarity_score),
                    camera_id,
                    ip_address,
                ),
            )
            return int(cursor.lastrowid)

    def log_simple_attempt(
        self,
        result: IdentificationResult,
        camera_id: str,
        confidence_tier: str = "N",
        similarity_score: float = 0.0,
        ip_address: str | None = None,
    ) -> int:
        return self.log_attempt(
            MatchResult(result=result, confidence_tier=confidence_tier, similarity_score=similarity_score),
            camera_id=camera_id,
            ip_address=ip_address,
        )

    def history(self, limit: int = 100) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT h.id, h.created_at, h.result, h.confidence_tier, h.similarity_score,
                       h.camera_id, h.ip_address, u.first_name, u.last_name
                FROM identification_history h
                LEFT JOIN users u ON u.id = h.user_id
                ORDER BY h.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()


def serialize_embedding(embedding: Sequence[float]) -> bytes:
    values = array.array("f", (float(value) for value in embedding))
    return values.tobytes()


def deserialize_embedding(payload: bytes) -> list[float]:
    values = array.array("f")
    values.frombytes(payload)
    return list(values)
