"""Possible overlaps of insurance policies that a person has checked and marked as verified.

A possible overlap (coverage_checks.py) is two policies of the same kind.
Once a person has compared them and marked the overlap as verified, it is
no longer shown among the findings. What was marked is kept in the
workspace's settings, by the kind of insurance and the two policies: a
third policy of that kind is a new pair and is shown again. A verified
overlap can be shown again.
"""

import json
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from document_assistant.coverage_checks import POSSIBLE_OVERLAP, Finding
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

# The name of the setting in workspace_settings: a JSON list of overlap IDs.
SETTING = "verified_overlaps"


def overlap_id(finding: Finding) -> str:
    """What names an overlap: its kind of insurance and the keys of its two policies."""
    return "|".join([finding.cover, *sorted(finding.contracts)])


def verified_overlaps(database_path: Path = DATABASE_PATH) -> set[str]:
    """The IDs of the overlaps marked as verified in the workspace."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute("SELECT value FROM workspace_settings WHERE name = ?", (SETTING,)).fetchone()
    return set(json.loads(row["value"])) if row else set()


def _save(identifiers: set[str], database_path: Path) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO workspace_settings (name, value) VALUES (?, ?)
            ON CONFLICT (name) DO UPDATE SET value = excluded.value
            """,
            (SETTING, json.dumps(sorted(identifiers))),
        )


def mark_verified(finding: Finding, database_path: Path = DATABASE_PATH) -> None:
    """Keep that a person compared the two policies of an overlap; it is then no longer shown."""
    if finding.status != POSSIBLE_OVERLAP:
        raise ValueError("Only a possible overlap can be marked as verified.")
    _save(verified_overlaps(database_path) | {overlap_id(finding)}, database_path)


def show_again(identifier: str, database_path: Path = DATABASE_PATH) -> None:
    """Show a verified overlap among the findings again."""
    _save(verified_overlaps(database_path) - {identifier}, database_path)


def split_verified(
    findings: Sequence[Finding], database_path: Path = DATABASE_PATH
) -> tuple[list[Finding], list[Finding]]:
    """(the findings to show, the possible overlaps marked as verified), each in the order given."""
    verified = verified_overlaps(database_path)
    hidden = [
        finding for finding in findings if finding.status == POSSIBLE_OVERLAP and overlap_id(finding) in verified
    ]
    return [finding for finding in findings if finding not in hidden], hidden
