"""SQLite policy registry and persisted audit reports."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .schemas import AuditQueryResponse, StrictModel, VerdictType


class PolicyRecord(StrictModel):
    doc_id: str
    policy_name: str
    filename: str
    page_count: int
    chunk_count: int
    table_count: int
    embedding_provider: str
    created_at_utc: str


class HistoryEntry(StrictModel):
    query_id: str
    doc_id: str
    policy_name: str
    question: str
    retrieval_mode: str
    verdict: VerdictType
    abstained: bool
    total_ms: float
    prompt_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    created_at_utc: str
    response: AuditQueryResponse


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class SQLiteStore:
    def __init__(self, path: Path = Path("storage/policy_lens.db")) -> None:
        self.path = path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS policies (
                    doc_id TEXT PRIMARY KEY,
                    policy_name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    table_count INTEGER NOT NULL,
                    embedding_provider TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS query_history (
                    query_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    policy_name TEXT NOT NULL,
                    question TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    response_json TEXT NOT NULL,
                    total_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS query_history_created
                    ON query_history (created_at_utc DESC);
            """)

    def policy_count(self) -> int:
        with self._connection() as db:
            return db.execute("SELECT COUNT(*) FROM policies").fetchone()[0]

    def list_policies(self) -> list[PolicyRecord]:
        with self._connection() as db:
            rows = db.execute("SELECT * FROM policies ORDER BY created_at_utc DESC, doc_id")
            return [PolicyRecord.model_validate(dict(row)) for row in rows]

    def get_policy(self, doc_id: str) -> PolicyRecord | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM policies WHERE doc_id = ?", (doc_id,)).fetchone()
            return PolicyRecord.model_validate(dict(row)) if row else None

    def add_policy(self, policy: PolicyRecord) -> None:
        with self._connection() as db:
            db.execute("""
                INSERT INTO policies (
                    doc_id, policy_name, filename, page_count, chunk_count, table_count,
                    embedding_provider, created_at_utc
                ) VALUES (
                    :doc_id, :policy_name, :filename, :page_count, :chunk_count, :table_count,
                    :embedding_provider, :created_at_utc
                )
            """, policy.model_dump())

    def delete_policy(self, doc_id: str) -> bool:
        with self._connection() as db:
            return db.execute("DELETE FROM policies WHERE doc_id = ?", (doc_id,)).rowcount == 1

    def add_query(self, report: AuditQueryResponse) -> None:
        with self._connection() as db:
            db.execute("""
                INSERT INTO query_history (
                    query_id, doc_id, policy_name, question, retrieval_mode, verdict, abstained,
                    response_json, total_ms, prompt_tokens, output_tokens, estimated_cost_usd,
                    created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                report.query_id, report.doc_id, report.policy_name, report.question,
                report.retrieval_mode, report.answer.verdict.value, report.answer.abstained,
                report.model_dump_json(), report.telemetry.total_ms, report.telemetry.prompt_tokens,
                report.telemetry.output_tokens, report.telemetry.estimated_cost_usd, utc_timestamp(),
            ))

    def list_history(self, limit: int = 20) -> list[HistoryEntry]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM query_history ORDER BY created_at_utc DESC, rowid DESC LIMIT ?", (limit,)
            )
            entries = []
            for row in rows:
                fields = dict(row)
                fields["verdict"] = VerdictType(fields["verdict"])
                fields["abstained"] = bool(fields["abstained"])
                fields["response"] = AuditQueryResponse.model_validate_json(fields.pop("response_json"))
                entries.append(HistoryEntry.model_validate(fields))
            return entries

    def delete_query(self, query_id: str) -> bool:
        with self._connection() as db:
            return db.execute("DELETE FROM query_history WHERE query_id = ?", (query_id,)).rowcount == 1
