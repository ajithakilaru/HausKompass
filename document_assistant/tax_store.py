"""Possible tax deductions found in saved documents, and the user's decisions."""

import json
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)

SUGGESTED = "suggested"
ACCEPTED = "accepted"
REJECTED = "rejected"
STATUSES = (SUGGESTED, ACCEPTED, REJECTED)

# Where a claim's tax year comes from: a written payment date, or the year
# the costs belong to, which may differ from the year they were paid.
YEAR_FROM_PAYMENT = "payment"
YEAR_FROM_PERIOD = "period"
YEAR_FROM_USER = "user"


@dataclass(frozen=True)
class NewTaxClaim:
    document_id: str
    filename: str
    category: str
    description: str
    amount: float
    labour_cost: float | None
    tax_year: int | None
    year_source: str | None
    page: int | None
    quote: str
    # 12 for a monthly amount, 1 for a one-off or yearly one.
    payments_per_year: int = 1


@dataclass(frozen=True, kw_only=True)
class TaxClaim(NewTaxClaim):
    claim_id: int
    status: str


@dataclass(frozen=True)
class TaxScan:
    document_id: str
    filename: str
    scanned_at: str
    # Categories the document concerns without stating a usable amount.
    unstated_categories: list[str]
    # Items the AI reported that could not be found in the document.
    removed_items: int


def save_tax_scan(
    document_id: str,
    filename: str,
    claims: list[NewTaxClaim],
    unstated_categories: list[str],
    removed_items: int,
    database_path: Path = DATABASE_PATH,
) -> int:
    """Store a document's scan result; return how many claims were new.

    Suggestions from an earlier scan of the document are replaced; claims the
    user already accepted or rejected are kept as they are.
    """
    initialize_database(database_path)
    now = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "DELETE FROM tax_claims WHERE document_id = ? AND status = ?",
            (document_id, SUGGESTED),
        )
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO tax_claims (
                document_id, filename, category, description, amount,
                labour_cost, tax_year, year_source, page, quote,
                payments_per_year, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    claim.document_id,
                    claim.filename,
                    claim.category,
                    claim.description,
                    claim.amount,
                    claim.labour_cost,
                    claim.tax_year,
                    claim.year_source,
                    claim.page,
                    claim.quote,
                    claim.payments_per_year,
                    now,
                )
                for claim in claims
            ],
        )
        added = connection.total_changes - before
        connection.execute(
            """
            INSERT OR REPLACE INTO tax_scans (
                document_id, filename, scanned_at, unstated_json, removed_items
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                now,
                json.dumps(sorted(set(unstated_categories))),
                removed_items,
            ),
        )
    return added


def list_tax_scans(database_path: Path = DATABASE_PATH) -> list[TaxScan]:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, filename, scanned_at, unstated_json, removed_items
            FROM tax_scans ORDER BY filename
            """
        ).fetchall()
    return [
        TaxScan(
            row["document_id"],
            row["filename"],
            row["scanned_at"],
            json.loads(row["unstated_json"]),
            row["removed_items"],
        )
        for row in rows
    ]


def list_tax_claims(database_path: Path = DATABASE_PATH) -> list[TaxClaim]:
    """All claims, by tax year, document, and the order they were found."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT claim_id, document_id, filename, category, description, amount,
                labour_cost, tax_year, year_source, page, quote,
                payments_per_year, status
            FROM tax_claims
            ORDER BY tax_year IS NULL, tax_year, filename, claim_id
            """
        ).fetchall()
    return [TaxClaim(**dict(row)) for row in rows]


def set_tax_claim_status(
    claim_id: int, status: str, database_path: Path = DATABASE_PATH
) -> None:
    if status not in STATUSES:
        raise ValueError(f"Unknown status {status!r}.")
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE tax_claims SET status = ? WHERE claim_id = ?", (status, claim_id)
        )


def set_tax_claim_year(
    claim_id: int, tax_year: int, database_path: Path = DATABASE_PATH
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE tax_claims SET tax_year = ?, year_source = ? WHERE claim_id = ?",
            (tax_year, YEAR_FROM_USER, claim_id),
        )
