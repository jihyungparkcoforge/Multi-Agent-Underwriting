"""Readable provider summaries scoped to one underwriting case and execution."""

import hashlib
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool, tool


@dataclass(frozen=True)
class CaseRun:
    case_id: str = field(default_factory=lambda: uuid4().hex)
    run_id: str = field(default_factory=lambda: uuid4().hex)
    path: Path = Path("artifacts/cases.sqlite3")

    @classmethod
    def for_application(cls, content: bytes, snapshot: date, path: Path) -> "CaseRun":
        digest = hashlib.sha256(content).hexdigest()
        key = f"urn:underwriting:application:{snapshot.isoformat()}:{digest}"
        return cls(case_id=uuid5(NAMESPACE_URL, key).hex, path=path)

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def _summaries(self, db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS summaries (
            case_id TEXT, run_id TEXT, stage TEXT, message_id TEXT, position INTEGER, summary TEXT,
            PRIMARY KEY (case_id, run_id, stage, message_id, position))""")

    def save_messages(self, stage: str, messages: Sequence[BaseMessage]) -> None:
        rows = []
        for message in messages:
            if not isinstance(message, AIMessage) or not isinstance(message.content, list):
                continue
            message_id = message.id or uuid4().hex
            for position, block in enumerate(message.content):
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind not in ("thinking", "reasoning"):
                    continue
                summary = block.get(kind)
                if isinstance(summary, str) and summary.strip():
                    rows.append((self.case_id, self.run_id, stage, message_id, position, summary))

        if rows:
            with self.connection() as db:
                self._summaries(db)
                db.executemany("INSERT OR IGNORE INTO summaries VALUES (?, ?, ?, ?, ?, ?)", rows)

    def search_tool(self) -> BaseTool:
        @tool
        def search_case_summaries(query: str = "") -> list[dict[str, str]]:
            """Find earlier reasoning summaries in this run by text. Empty query lists all."""
            with self.connection() as db:
                self._summaries(db)
                rows = db.execute(
                    """SELECT stage, summary FROM summaries WHERE case_id=? AND run_id=?
                       AND instr(lower(summary), lower(?)) > 0 ORDER BY rowid""",
                    (self.case_id, self.run_id, query.strip()),
                )
                return [{"stage": stage, "summary": summary} for stage, summary in rows]

        return search_case_summaries
