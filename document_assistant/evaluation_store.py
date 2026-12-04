"""The saved runs of the RAG evaluation, in the account's database."""

import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)
from document_assistant.evaluation_cases import CaseResult, EvaluationRun


def save_evaluation_run(run: EvaluationRun, database_path: Path = DATABASE_PATH) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO rag_evaluation_runs (
                run_id, created_at, chat_model, judge_model, embedding_model,
                results_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.created_at,
                run.chat_model,
                run.judge_model,
                run.embedding_model,
                json.dumps([asdict(result) for result in run.results], ensure_ascii=False),
            ),
        )


def list_evaluation_runs(database_path: Path = DATABASE_PATH) -> list[EvaluationRun]:
    """All saved runs, newest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute("SELECT * FROM rag_evaluation_runs ORDER BY created_at DESC").fetchall()
    return [
        EvaluationRun(
            run_id=row["run_id"],
            created_at=row["created_at"],
            chat_model=row["chat_model"],
            judge_model=row["judge_model"],
            embedding_model=row["embedding_model"],
            results=[CaseResult(**result) for result in json.loads(row["results_json"])],
        )
        for row in rows
    ]


def delete_evaluation_run(run_id: str, database_path: Path = DATABASE_PATH) -> bool:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute("DELETE FROM rag_evaluation_runs WHERE run_id = ?", (run_id,))
    return cursor.rowcount == 1
