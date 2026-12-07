"""The steps that bring a database up to date, one function per schema version.

document_store.py runs them in order (_MIGRATIONS) and explains the rules:
append a step, never edit a released one. schema_rollback.py holds the way
back for each step.
"""

from datetime import UTC, datetime

from document_assistant import database


def create_tables(connection: database.Connection) -> None:
    """Version 1: every table as it was when versions were introduced.

    Databases from before that carry no version and hold some or all of
    these tables, so each statement leaves alone what is already there.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            category TEXT NOT NULL,
            summary TEXT NOT NULL,
            saved_at TEXT NOT NULL,
            pdf_bytes BLOB NOT NULL,
            extraction_json TEXT
        )
        """
    )
    # Databases created before structured extraction lack this column.
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(documents)")}
    if "extraction_json" not in columns:
        connection.execute("ALTER TABLE documents ADD COLUMN extraction_json TEXT")
    # Embeddings of masked document chunks, used for library search.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS document_chunks (
            document_id TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS document_chunks_document_id
        ON document_chunks (document_id)
        """
    )
    # Answers document_chunk_counts() without reading a single vector.
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS document_chunks_model_document
        ON document_chunks (embedding_model, document_id)
        """
    )
    # Deadlines the user confirmed for the calendar. They are kept when
    # the document itself is deleted from the library.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS calendar_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            due_date TEXT NOT NULL,
            title TEXT NOT NULL,
            page INTEGER,
            remind_days_before INTEGER NOT NULL,
            done INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            UNIQUE (document_id, due_date, title)
        )
        """
    )
    # Chat conversations for history and export. Messages are stored
    # with personal data restored, like the saved documents themselves.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            context TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            messages_json TEXT NOT NULL
        )
        """
    )
    # Embeddings of the curated reference notes, keyed by a hash of the
    # section text so edited sections are embedded again.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS knowledge_embeddings (
            text_hash TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            embedding BLOB NOT NULL,
            PRIMARY KEY (text_hash, embedding_model)
        )
        """
    )
    # Possible tax deductions found in saved documents. status is
    # 'suggested' until the user accepts or rejects one. Like calendar
    # events, they are kept when the document is deleted.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS tax_claims (
            claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT NOT NULL,
            amount REAL NOT NULL,
            labour_cost REAL,
            tax_year INTEGER,
            year_source TEXT,
            page INTEGER,
            quote TEXT NOT NULL,
            payments_per_year INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'suggested',
            created_at TEXT NOT NULL,
            UNIQUE (document_id, category, amount, quote)
        )
        """
    )
    # Which saved documents were scanned for tax items, and the
    # categories each one concerns without stating a usable amount.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS tax_scans (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            scanned_at TEXT NOT NULL,
            unstated_json TEXT NOT NULL,
            removed_items INTEGER NOT NULL
        )
        """
    )
    # Results of RAG evaluation runs over the synthetic test documents.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_evaluation_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            chat_model TEXT NOT NULL,
            judge_model TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            results_json TEXT NOT NULL
        )
        """
    )
    # AI requests made per day, for the daily limit of an account.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_usage (
            day TEXT NOT NULL,
            kind TEXT NOT NULL,
            requests INTEGER NOT NULL,
            PRIMARY KEY (day, kind)
        )
        """
    )
    # What went wrong in AI work per day, for the error rates.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_events (
            day TEXT NOT NULL,
            event TEXT NOT NULL,
            count INTEGER NOT NULL,
            PRIMARY KEY (day, event)
        )
        """
    )
    # A chat whose answer waits for the user's decision, so that it
    # survives a restart (paused_answers.py). One row per chat.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paused_answers (
            chat TEXT PRIMARY KEY,
            saved_at TEXT NOT NULL,
            paused_json TEXT NOT NULL
        )
        """
    )
    # The items of the LangGraph store: what the user asked the
    # assistant to remember across conversations.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            value_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (namespace, key)
        )
        """
    )
    # Tools and plugins the account has switched off (or on again).
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS tool_settings (
            name TEXT PRIMARY KEY,
            enabled INTEGER NOT NULL
        )
        """
    )
    # Tokens and cost of the calls to the AI model, added up per day.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS token_usage (
            day TEXT NOT NULL,
            kind TEXT NOT NULL,
            model TEXT NOT NULL,
            calls INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            cost REAL NOT NULL,
            calls_without_cost INTEGER NOT NULL,
            PRIMARY KEY (day, kind, model)
        )
        """
    )


def add_workspace_settings(connection: database.Connection) -> None:
    """Version 2: what a workspace knows about itself (workspaces.py).

    The Personal database keeps here whether the account has chosen how
    to use the app and which workspace it had open; the database of a
    business workspace keeps its name. Nothing else changes, so an
    earlier version of the app works again once this table is dropped
    (schema_rollback.py).
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS workspace_settings (
            name TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    # An account that has used the app keeps its Personal workspace and is
    # not asked how it wants to use the app.
    used = any(
        connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
        for table in (
            "documents",
            "conversations",
            "calendar_events",
            "tax_claims",
            "memories",
            "ai_usage",
        )
    )
    if used:
        connection.execute("INSERT OR IGNORE INTO workspace_settings (name, value) VALUES ('onboarded', '1')")


def add_business_profile(connection: database.Connection) -> None:
    """Version 3: the profile of a business workspace (business_profile.py).

    Every save of the profile is a row, so the rows are its history. The
    second table notes which saved documents support which entry. Both
    stay empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_profile_versions (
            version INTEGER PRIMARY KEY AUTOINCREMENT,
            saved_at TEXT NOT NULL,
            profile_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_profile_documents (
            field TEXT NOT NULL,
            document_id TEXT NOT NULL,
            linked_at TEXT NOT NULL,
            PRIMARY KEY (field, document_id)
        )
        """
    )


def add_business_documents(connection: database.Connection) -> None:
    """Version 4: what a business workspace knows about a document (business_documents.py).

    One row beside the row in documents: category, direction, confidence,
    review status, and the values read, with the uploaded file where the
    saved PDF is not that file, and the XML of a structured invoice. Stays
    empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_documents (
            document_id TEXT PRIMARY KEY,
            media_type TEXT NOT NULL,
            category TEXT NOT NULL,
            direction TEXT NOT NULL,
            confidence REAL NOT NULL,
            review_status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            original_bytes BLOB,
            invoice_xml BLOB,
            added_at TEXT NOT NULL
        )
        """
    )


def add_invoices(connection: database.Connection) -> None:
    """Version 5: the invoices of a business workspace (invoices.py).

    One row beside the business row of a document that is an invoice, a
    credit note, or a payment reminder: its values, where each was read,
    and its payment status. Every correction and every change of the
    payment status is a row of invoice_changes, so the rows are the
    history. Both stay empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS invoices (
            document_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            data_json TEXT NOT NULL,
            payment_status TEXT NOT NULL,
            paid_amount TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS invoice_changes (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            changed_at TEXT NOT NULL,
            field TEXT NOT NULL,
            old_value TEXT NOT NULL,
            new_value TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS invoice_changes_document ON invoice_changes (document_id, change_id)"
    )


def add_business_events(connection: database.Connection) -> None:
    """Version 6: the deadlines and actions of a business workspace (business_events.py).

    One row for each thing to do that was found in a business document.
    event_key names the thing itself, so finding it again adds nothing.
    business_event_changes is the history of what a person did with an
    event, and business_event_scans notes which documents were looked
    through. All three stay empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_key TEXT NOT NULL UNIQUE,
            event_type TEXT NOT NULL,
            workspace_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            subject TEXT NOT NULL,
            page INTEGER,
            passage TEXT NOT NULL,
            trigger_date TEXT,
            due_date TEXT,
            date_basis TEXT NOT NULL,
            action_kind TEXT NOT NULL,
            priority TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            snoozed_until TEXT,
            reminder_offsets TEXT NOT NULL,
            responsible TEXT NOT NULL,
            rule_id TEXT NOT NULL DEFAULT '',
            rule_version TEXT NOT NULL DEFAULT '',
            flags_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_event_changes (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            changed_at TEXT NOT NULL,
            change TEXT NOT NULL,
            old_value TEXT NOT NULL,
            new_value TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS business_event_scans (
            document_id TEXT PRIMARY KEY,
            scanned_at TEXT NOT NULL
        )
        """
    )


def add_contracts(connection: database.Connection) -> None:
    """Version 7: what was read from the contracts and policies of a business workspace (contracts.py).

    One row for each business document of a contract category, with the
    facts read from it and the version of the rules that read them. The
    table stays empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS contract_records (
            document_id TEXT PRIMARY KEY,
            document_kind TEXT NOT NULL,
            facts_json TEXT NOT NULL,
            reader_version INTEGER NOT NULL,
            read_at TEXT NOT NULL
        )
        """
    )


def add_cash_flow(connection: database.Connection) -> None:
    """Version 8: the money that came in and went out of a business workspace (cash_flow.py).

    One row for each transaction a person entered. A deleted transaction
    keeps its row and gets the time it was deleted. Every entry, change,
    deletion, and restoring is a row of cash_flow_changes, and every
    opening balance that was saved is a row of its table, so the rows are
    the history. Amounts are decimal numbers stored as text. All three
    tables stay empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_transactions (
            transaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id TEXT NOT NULL,
            transaction_date TEXT NOT NULL,
            transaction_type TEXT NOT NULL,
            amount TEXT NOT NULL,
            currency TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            payment_method TEXT NOT NULL DEFAULT '',
            counterparty TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL,
            document_id TEXT NOT NULL DEFAULT '',
            invoice_id TEXT NOT NULL DEFAULT '',
            reconciliation_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS cash_flow_transactions_date
        ON cash_flow_transactions (transaction_date, transaction_id)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_changes (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id INTEGER NOT NULL,
            changed_at TEXT NOT NULL,
            change TEXT NOT NULL,
            old_value TEXT NOT NULL,
            new_value TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS cash_flow_changes_transaction ON cash_flow_changes (transaction_id, change_id)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_opening_balances (
            version INTEGER PRIMARY KEY AUTOINCREMENT,
            saved_at TEXT NOT NULL,
            balance_date TEXT NOT NULL,
            amount TEXT NOT NULL,
            currency TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        )
        """
    )


def add_cash_flow_planning(connection: database.Connection) -> None:
    """Version 9: the categories of a workspace and its recurring and planned entries.

    cash_flow_categories holds the categories a workspace added and the
    default ones it renamed or archived; the default categories themselves
    are in code (cash_flow.py), so the table is empty until a workspace
    changes something. A recurrence is the rule ("850 EUR rent, monthly,
    from 01.01.2026"); a planned entry is one day the rule falls on. A
    planned entry is not a transaction: it becomes one only when a person
    marks it as completed. One rule has one planned entry for one day, so
    generating twice adds nothing. All tables stay empty in a Personal
    database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_categories (
            category_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            is_default INTEGER NOT NULL DEFAULT 0,
            archived_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_category_changes (
            change_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_id TEXT NOT NULL,
            changed_at TEXT NOT NULL,
            change TEXT NOT NULL,
            old_value TEXT NOT NULL,
            new_value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_recurrences (
            recurrence_id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id TEXT NOT NULL,
            transaction_type TEXT NOT NULL,
            amount TEXT NOT NULL,
            currency TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            payment_method TEXT NOT NULL DEFAULT '',
            counterparty TEXT NOT NULL DEFAULT '',
            frequency TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_planned (
            planned_id INTEGER PRIMARY KEY AUTOINCREMENT,
            recurrence_id INTEGER NOT NULL,
            planned_date TEXT NOT NULL,
            status TEXT NOT NULL,
            transaction_id INTEGER,
            updated_at TEXT NOT NULL,
            UNIQUE (recurrence_id, planned_date)
        )
        """
    )
    # Version 8 had three categories that are no longer default ones. A workspace
    # that used one keeps it, as a category of its own.
    now = datetime.now(UTC).isoformat(timespec="seconds")
    for category_id, kind, name in (
        ("events", "income", "Events and bookings"),
        ("fees", "expense", "Fees and bank charges"),
        ("taxes", "expense", "Taxes and duties"),
    ):
        if connection.execute(
            "SELECT 1 FROM cash_flow_transactions WHERE category = ? LIMIT 1", (category_id,)
        ).fetchone():
            connection.execute(
                """
                INSERT OR IGNORE INTO cash_flow_categories (category_id, kind, name, is_default, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?)
                """,
                (category_id, kind, name, now, now),
            )


def add_invoice_settlements(connection: database.Connection) -> None:
    """Version 10: what pays an invoice or a credit note (invoice_payments.py).

    One row for each payment a person confirmed: which invoice, which
    transaction of the cash flow, how much, and on which day. A credit
    note set off against an invoice is a row without a transaction. A
    payment that was reversed keeps its row and gets the time and the
    reason. One transaction pays one invoice once, and one credit note is
    set off against one invoice once, as long as neither is reversed; the
    database itself refuses a second row. The table stays empty in a
    Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS invoice_settlements (
            settlement_id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            transaction_id INTEGER,
            credit_note_id TEXT NOT NULL DEFAULT '',
            amount TEXT NOT NULL,
            currency TEXT NOT NULL,
            settled_on TEXT NOT NULL,
            created_transaction INTEGER NOT NULL DEFAULT 0,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            reversed_at TEXT,
            reversal_note TEXT NOT NULL DEFAULT ''
        )
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS invoice_settlements_one_payment
        ON invoice_settlements (invoice_id, transaction_id)
        WHERE reversed_at IS NULL AND transaction_id IS NOT NULL
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS invoice_settlements_one_credit
        ON invoice_settlements (invoice_id, credit_note_id)
        WHERE reversed_at IS NULL AND credit_note_id != ''
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS invoice_settlements_transaction ON invoice_settlements (transaction_id)"
    )


def add_cash_flow_imports(connection: database.Connection) -> None:
    """Version 11: imports of transactions from CSV files (cash_flow_import.py).

    One row for each import a person confirmed: its batch ID, the file's
    name, size, and SHA-256, how the columns were mapped, how many rows were
    imported and left out, and, once it was rolled back, when and why. One
    row for each imported transaction links it to its batch and to the row
    of the file it came from. Rolling back keeps both: the transactions are
    deleted the way a person deletes one, so their history stays. The
    tables stay empty in a Personal database.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_imports (
            batch_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            encoding TEXT NOT NULL,
            delimiter TEXT NOT NULL,
            mapping TEXT NOT NULL,
            rows_in_file INTEGER NOT NULL,
            imported INTEGER NOT NULL,
            left_out INTEGER NOT NULL,
            imported_at TEXT NOT NULL,
            rolled_back_at TEXT,
            rollback_note TEXT NOT NULL DEFAULT ''
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cash_flow_import_rows (
            batch_id TEXT NOT NULL,
            row_number INTEGER NOT NULL,
            transaction_id INTEGER NOT NULL,
            row_sha256 TEXT NOT NULL,
            PRIMARY KEY (batch_id, row_number)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS cash_flow_import_rows_transaction ON cash_flow_import_rows (transaction_id)"
    )


def add_document_texts(connection: database.Connection) -> None:
    """Version 12: the text read from each saved document (document_search.py).

    Search used to read the stored PDF again for every hit, with text
    recognition for scans, and again after every restart. The text is kept
    here instead, unmasked like the PDF beside it and encrypted the same way.
    A document whose text cannot be read is recorded too (unreadable = 1),
    so it is not tried again on every search. Derived data: it can always be
    read again from the PDF, so going back drops it.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS document_texts (
            document_id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            unreadable INTEGER NOT NULL DEFAULT 0
        )
        """
    )


def add_calendar_repeats(connection: database.Connection) -> None:
    """Version 13: deadlines that repeat every week or every month (calendar_store.py).

    repeats is empty for a deadline that happens once, as every deadline
    did before. A repeating one keeps its first date in due_date and the
    last date marked done in done_through. An earlier app reads neither
    column; going back is refused while a deadline repeats.
    """
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(calendar_events)")}
    if "repeats" not in columns:
        connection.execute("ALTER TABLE calendar_events ADD COLUMN repeats TEXT NOT NULL DEFAULT ''")
    if "done_through" not in columns:
        connection.execute("ALTER TABLE calendar_events ADD COLUMN done_through TEXT")


def add_cash_flow_accounts(connection: database.Connection) -> None:
    """Version 14: the account a transaction moved money on, and the opening balance of each account (cash_flow.py).

    account is "bank" or "cash", or empty for a transaction entered before
    (it counts by its payment method). transfer_direction says whether an
    internal transfer brought money into its account or took it out; it is
    empty for every other type. An opening balance with an empty account is
    the one of all accounts together, as every opening balance was before.
    The tables stay empty in a Personal database; going back drops the columns.
    """
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(cash_flow_transactions)")}
    if "account" not in columns:
        connection.execute("ALTER TABLE cash_flow_transactions ADD COLUMN account TEXT NOT NULL DEFAULT ''")
    if "transfer_direction" not in columns:
        connection.execute(
            "ALTER TABLE cash_flow_transactions ADD COLUMN transfer_direction TEXT NOT NULL DEFAULT ''"
        )
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(cash_flow_opening_balances)")}
    if "account" not in columns:
        connection.execute("ALTER TABLE cash_flow_opening_balances ADD COLUMN account TEXT NOT NULL DEFAULT ''")
