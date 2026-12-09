"""The "Import" tab of the Cash flow page: past transactions, checked before anything is saved.

They come from a CSV file the person uploads, or from a bank statement or
cash report already in the workspace's documents (cash_flow_documents.py),
whose bookings are read into the same kind of file. For a CSV file the
person chooses which column holds which field. Either way they see
every row as it would be saved: ready, a possible duplicate, or in need of a
correction. Cells can be corrected and rows left out in the table. Nothing
is saved until the person confirms and imports; every import can be rolled
back with a reason. The checks are in cash_flow_csv.py and
cash_flow_import.py; this module only shows them.
"""

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.cash_flow import ACCOUNT_LABELS, BANK_ACCOUNT, CashFlowError
from document_assistant.cash_flow_csv import (
    AMOUNT,
    MAPPED_FIELDS,
    REQUIRED,
    CsvFile,
    ImportFileError,
    detect_decimal,
    read_csv,
    suggest_mapping,
)
from document_assistant.cash_flow_documents import MAPPING, statement_csv, statements_in_documents
from document_assistant.cash_flow_import import (
    DUPLICATE,
    PROBLEM,
    READY,
    STATUS_LABELS,
    Choices,
    ImportBatch,
    ImportOptions,
    ImportPreview,
    Note,
    PreviewRow,
    add_missing_categories,
    commit_import,
    imported_rows,
    list_imports,
    missing_categories,
    preview_import,
    rollback_import,
    rows_to_import,
)
from document_assistant.i18n import t
from document_assistant.invoice_cash_ui import payment_suggestions

KEY = "cfi"
STATE_KEY = "cfi_state"
MESSAGE_KEY = "cfi_message"
# Where the transactions come from.
FROM_FILE = "file"
FROM_DOCUMENTS = "documents"
SOURCE_LABELS = {
    FROM_FILE: "A CSV file",
    FROM_DOCUMENTS: "A bank statement or cash report in your documents",
}
STATUS_ICONS = {READY: "✅", DUPLICATE: "⚠️", PROBLEM: "❌"}


def _key(name: str) -> str:
    return f"{KEY}_{name}"


def note_text(note: Note) -> str:
    return t(note.message, **dict(note.values))


def problem_text(problems: dict[str, str]) -> str:
    return "; ".join(
        (f"{t(MAPPED_FIELDS[name])}: " if name in MAPPED_FIELDS else "") + t(message)
        for name, message in problems.items()
    )


def _state(file: CsvFile) -> dict:
    """The person's choices for this file; new choices for a new file."""
    state = st.session_state.get(STATE_KEY)
    if not state or state.get("sha256") != file.sha256:
        state = {"sha256": file.sha256, "corrections": {}, "skipped": set(), "keep": set(), "version": 0}
        st.session_state[STATE_KEY] = state
    return state


def _choices(state: dict) -> Choices:
    return Choices(
        corrections={line: dict(values) for line, values in state["corrections"].items()},
        skipped=frozenset(state["skipped"]),
        keep_duplicates=frozenset(state["keep"]),
    )


def _options(file: CsvFile) -> ImportOptions:
    first, second, third = st.columns(3)
    header_line = first.number_input(
        t("Header line"),
        min_value=1,
        max_value=max(1, min(20, len(file.lines) - 1)),
        value=1,
        step=1,
        key=_key(f"header_{file.sha256[:12]}"),
        help=t("The line that names the columns. Lines above it, such as a bank's notes, are left out."),
    )
    headers = file.headers(int(header_line))
    suggested = suggest_mapping(headers)
    amounts = []
    if AMOUNT in suggested:
        position = headers.index(suggested[AMOUNT])
        amounts = [cells[position] for _, cells in file.rows(int(header_line)) if position < len(cells)]
    decimals = [",", "."]
    decimal = second.radio(
        t("Decimal separator"),
        decimals,
        index=decimals.index(detect_decimal(amounts)),
        format_func=lambda value: t("Comma (1.234,56)") if value == "," else t("Point (1,234.56)"),
        key=_key(f"decimal_{file.sha256[:12]}"),
        horizontal=True,
    )
    currency = third.text_input(
        t("Currency if the file has none"), value="EUR", max_chars=3, key=_key(f"currency_{file.sha256[:12]}")
    )
    account = _account_choice(BANK_ACCOUNT, _key(f"account_{file.sha256[:12]}"))
    return ImportOptions(
        decimal=decimal, currency=currency.strip().upper() or "EUR", header_line=int(header_line), account=account
    )


def _account_choice(default: str, key: str) -> str:
    """The account of the rows that name none: the bank account or the cash box."""
    accounts = list(ACCOUNT_LABELS)
    return str(
        st.selectbox(
            t("Account of the rows that name none"),
            accounts,
            index=accounts.index(default),
            format_func=lambda value: t(ACCOUNT_LABELS[value]),
            key=key,
            help=t(
                "The balance of the bank account and of the cash box is counted apart. A transfer between "
                "them is saved on each, with its direction from the sign of the amount."
            ),
        )
    )


def _mapping(file: CsvFile, options: ImportOptions) -> dict[str, str]:
    headers = list(file.headers(options.header_line))
    suggested = suggest_mapping(headers)
    st.markdown(f"**{t('Which column holds what')}**")
    columns = st.columns(4)
    mapping = {}
    for index, (name, label) in enumerate(MAPPED_FIELDS.items()):
        choices = ["", *headers]
        default = suggested.get(name, "")
        mapping[name] = columns[index % 4].selectbox(
            t(label) + (" *" if name in REQUIRED else ""),
            choices,
            index=choices.index(default) if default in choices else 0,
            format_func=lambda value: value or t("(not in the file)"),
            key=_key(f"map_{name}_{file.sha256[:12]}_{options.header_line}"),
        )
    return mapping


def _table(preview: ImportPreview, state: dict) -> pd.DataFrame:
    fields = [name for name in MAPPED_FIELDS if name in preview.mapping]
    rows = []
    for row in preview.rows:
        if row.status == PROBLEM:
            wanted = False
        elif row.status == DUPLICATE:
            wanted = row.line in state["keep"]
        else:
            wanted = row.line not in state["skipped"]
        rows.append(
            {
                "line": row.line,
                "import": wanted,
                "status": f"{STATUS_ICONS[row.status]} {t(STATUS_LABELS[row.status])}",
                **{name: row.cells.get(name, "") for name in fields},
                "check": _check_text(row),
            }
        )
    return pd.DataFrame(rows)


def _check_text(row: PreviewRow) -> str:
    parts = []
    if row.problems:
        parts.append(problem_text(row.problems))
    parts += [note_text(note) for note in (*row.duplicates, *row.notes)]
    if row.corrected:
        parts.append(t("Corrected by you."))
    return " · ".join(parts)


def _apply_edits(preview: ImportPreview, before: pd.DataFrame, after: pd.DataFrame, state: dict) -> bool:
    """Take the edited table into the choices; True if anything changed."""
    changed = False
    by_line = {row.line: row for row in preview.rows}
    for (_, old), (_, new) in zip(before.iterrows(), after.iterrows()):
        line = int(old["line"])
        row = by_line[line]
        if bool(new["import"]) != bool(old["import"]):
            changed = True
            if row.status == DUPLICATE:
                (state["keep"].add if new["import"] else state["keep"].discard)(line)
            elif row.status == READY:
                (state["skipped"].discard if new["import"] else state["skipped"].add)(line)
        for name in preview.mapping:
            value = "" if pd.isna(new[name]) else str(new[name]).strip()
            if value != str(old[name]):
                state["corrections"].setdefault(line, {})[name] = value
                changed = True
    if changed:
        state["version"] += 1
    return changed


def _render_preview(file: CsvFile, mapping: dict[str, str], options: ImportOptions) -> None:
    state = _state(file)
    choices = _choices(state)
    try:
        preview = preview_import(file, mapping, options, choices)
    except ImportFileError as error:
        st.error(t(error.message, **error.values), icon=":material/error:")
        return
    except CashFlowError as error:
        st.warning(problem_text(error.problems), icon=":material/rule:")
        return
    for note in preview.file_notes:
        st.warning(note_text(note), icon=":material/content_copy:")
    chosen = rows_to_import(preview, choices)
    counts = {status: len(preview.of_status(status)) for status in STATUS_LABELS}
    first, second, third, fourth = st.columns(4)
    first.metric(t("Ready"), counts[READY])
    second.metric(t("Possible duplicates"), counts[DUPLICATE])
    third.metric(t("Need a correction"), counts[PROBLEM])
    fourth.metric(t("Will be imported"), len(chosen))
    st.caption(
        t(
            "Correct a cell in the table to fix a row. Rows that need a correction are never imported. "
            "Possible duplicates are imported only if you tick them."
        )
    )
    _render_missing_categories(preview)
    table = _table(preview, state)
    config = {
        "line": st.column_config.NumberColumn(t("Line"), disabled=True, width="small"),
        "import": st.column_config.CheckboxColumn(t("Import")),
        "status": st.column_config.TextColumn(t("State"), disabled=True),
        "check": st.column_config.TextColumn(t("What to check"), disabled=True, width="large"),
        **{name: st.column_config.TextColumn(t(MAPPED_FIELDS[name])) for name in preview.mapping},
    }
    edited = st.data_editor(
        table,
        column_config=config,
        hide_index=True,
        num_rows="fixed",
        key=_key(f"table_{file.sha256[:12]}_{state['version']}"),
    )
    if _apply_edits(preview, table, edited, state):
        st.rerun()
    confirmed = st.checkbox(
        t(
            "I checked the preview. Import {count} row(s) of {file} as transactions.",
            count=len(chosen),
            file=file.filename,
        ),
        key=_key(f"confirm_{preview.token}"),
    )
    if st.button(t("Import"), type="primary", disabled=not chosen, key=_key("commit"), icon=":material/upload:"):
        try:
            batch = commit_import(file, mapping, options, choices, preview.token, confirmed)
        except CashFlowError as error:
            st.error(problem_text(error.problems), icon=":material/error:")
            return
        st.session_state.pop(STATE_KEY, None)
        message = t("Imported {count} transaction(s) as import {batch}.", count=batch.imported, batch=batch.batch_id)
        imported = {transaction_id for _, transaction_id in imported_rows(batch.batch_id)}
        paying = sum(1 for match in payment_suggestions() if match.transaction.transaction_id in imported)
        if paying:
            message += " " + t(
                "{count} of them may pay open invoices: record them under Cash in and out on the Invoices page.",
                count=paying,
            )
        st.session_state[MESSAGE_KEY] = message
        st.rerun()


def _render_missing_categories(preview: ImportPreview) -> None:
    """The category names of the file that are not categories yet, and a button to add them."""
    missing = missing_categories(preview)
    if not missing:
        return
    st.info(
        t(
            "{count} category name(s) of the file are not among your categories: {names}.",
            count=len(missing),
            names=", ".join(name for _, name in missing),
        ),
        icon=":material/category:",
    )
    if st.button(t("Add them as new categories"), key=_key("add_categories"), icon=":material/add:"):
        try:
            added = add_missing_categories(preview)
        except CashFlowError as error:
            st.error(problem_text(error.problems), icon=":material/error:")
            return
        st.session_state[MESSAGE_KEY] = t("Added {count} categories.", count=len(added))
        st.rerun()


def _render_batch(batch: ImportBatch) -> None:
    state = (
        t("Rolled back on {date}: {reason}", date=batch.rolled_back_at[:10], reason=batch.rollback_note)
        if (batch.rolled_back_at)
        else t("Active")
    )
    with st.expander(f"{batch.filename} · {batch.imported_at[:10]} · {batch.batch_id} · {state}"):
        st.caption(
            t(
                "{imported} of {rows} row(s) imported, {left_out} left out. SHA-256 {sha}. Separator {delimiter}, "
                "encoding {encoding}.",
                imported=batch.imported,
                rows=batch.rows_in_file,
                left_out=batch.left_out,
                sha=batch.sha256[:16],
                delimiter=repr(batch.delimiter),
                encoding=batch.encoding,
            )
        )
        st.caption(
            t("Columns: {mapping}", mapping=", ".join(f"{t(MAPPED_FIELDS[k])} = {v}" for k, v in batch.mapping.items()))
        )
        if not batch.active:
            return
        reason = st.text_input(t("Why is this import rolled back?"), key=_key(f"reason_{batch.batch_id}"))
        sure = st.checkbox(
            t("Delete the {count} transaction(s) of this import.", count=batch.imported),
            key=_key(f"sure_{batch.batch_id}"),
        )
        if st.button(
            t("Roll back this import"),
            disabled=not sure,
            key=_key(f"rollback_{batch.batch_id}"),
            icon=":material/undo:",
        ):
            try:
                count = rollback_import(batch.batch_id, reason)
            except CashFlowError as error:
                st.error(problem_text(error.problems), icon=":material/error:")
                return
            st.session_state[MESSAGE_KEY] = t(
                "Rolled back import {batch}: {count} transaction(s) deleted.", batch=batch.batch_id, count=count
            )
            st.rerun()


def _render_file() -> None:
    upload = st.file_uploader(t("CSV file"), type=["csv", "txt"], key=_key("file"))
    if upload is None:
        return
    try:
        file = read_csv(upload.getvalue(), upload.name)
    except ImportFileError as error:
        st.error(t(error.message, **error.values), icon=":material/block:")
        return
    options = _options(file)
    mapping = _mapping(file, options)
    _render_preview(file, mapping, options)


def _render_documents() -> None:
    """The bookings of a bank statement or cash report in the inbox, into the same preview as a file."""
    found = statements_in_documents(known=st.session_state.setdefault(_key("statements"), {}))
    if not found:
        st.info(
            t(
                "No document in this workspace lists bookings to import. Add a bank statement or a cash "
                "report (PDF) under Profile & inbox."
            ),
            icon=":material/description:",
        )
        return
    index = st.selectbox(
        t("Document"),
        range(len(found)),
        format_func=lambda number: t(
            "{file} · {count} booking(s)", file=found[number][0].filename, count=len(found[number][1].bookings)
        ),
        key=_key("document"),
    )
    document, statement = found[index]
    st.caption(
        t(
            "Read from the document: the date, the amount with its sign, and the text of each booking. "
            "The type comes from words such as Privatentnahme or Geldtransit, else from the sign. "
            "Check each row before you import."
        )
    )
    if statement.left_out:
        st.warning(
            t(
                "{count} booking(s) are left out: the document does not show whether the money came in or went out.",
                count=statement.left_out,
            ),
            icon=":material/rule:",
        )
    account = _account_choice(statement.account, _key(f"document_account_{document.document_id[:12]}"))
    _render_preview(statement_csv(document.filename, statement), dict(MAPPING), ImportOptions(account=account))


def render_import() -> None:
    st.caption(
        t(
            "Import past transactions from a CSV file, such as a bank export. You check every row before anything "
            "is saved, and you can roll back an import later. At most 2 MB and 5000 rows."
        )
    )
    message = st.session_state.pop(MESSAGE_KEY, "")
    if message:
        st.success(message, icon=":material/check:")
    source = st.radio(
        t("Import from"),
        list(SOURCE_LABELS),
        format_func=lambda value: t(SOURCE_LABELS[value]),
        horizontal=True,
        key=_key("source"),
    )
    try:
        if source == FROM_DOCUMENTS:
            _render_documents()
        else:
            _render_file()
        batches = list_imports()
    except CashFlowError as error:
        st.info(problem_text(error.problems), icon=":material/info:")
        return
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if batches:
        st.subheader(t("Imports"), anchor=False)
        for batch in batches:
            _render_batch(batch)
