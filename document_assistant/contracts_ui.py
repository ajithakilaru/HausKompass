"""The Contracts & insurance page of a business workspace.

It shows what the workspace's policies, leases, and other contracts
state: a table per group (policies, other contracts) with one row per
contract, and below it each contract with every value and the line it
was read from, what changed from one
version of a contract to the next, and what the comparison of insurance
clauses with the policies found (coverage_checks.py).

A possible overlap that a person has compared can be marked as verified
(overlap_reviews.py): it then leaves the findings and their count, and is
listed under "Verified overlaps", from where it can be shown again.

Nothing here asks the AI model anything, and nothing here is advice:
the page says what documents state and where, and what it could not
find. The findings are worded and explained so that none reads as a
verified conclusion about being insured.
"""

from datetime import date
from functools import partial

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_profile import load_profile
from document_assistant.contract_reading import sync_contracts
from document_assistant.contracts import (
    CHANGE_LABELS,
    CHANGE_NOTICE,
    CONTRACT_TYPE_LABELS,
    COST,
    COST_LABELS,
    COVER,
    COVER_LABELS,
    DATE,
    DATE_LABELS,
    DEDUCTIBLE,
    DOCUMENT_KIND_LABELS,
    EXCLUSION,
    INCLUDED,
    LIMIT,
    PARTY,
    PARTY_LABELS,
    PERIOD_LABELS,
    REFERENCE,
    REQUIREMENT,
    RISK_LABELS,
    TERM,
    TERM_LABELS,
    Contract,
    Fact,
    Stated,
    list_contracts,
)
from document_assistant.coverage_checks import (
    CONFIRMED_EXCLUSION,
    INSUFFICIENT,
    NO_GAP,
    NOTES,
    POSSIBLE_OVERLAP,
    POTENTIAL_GAP,
    STATUS_LABELS,
    Citation,
    Finding,
    counts,
    coverage_findings,
    describe,
)
from document_assistant.i18n import t
from document_assistant.invoices import money, parse_amount
from document_assistant.overlap_reviews import mark_verified, overlap_id, show_again, split_verified
from document_assistant.source_preview import render_document_preview, source_link

_COLOURS = {
    CONFIRMED_EXCLUSION: "red",
    POTENTIAL_GAP: "orange",
    POSSIBLE_OVERLAP: "violet",
    INSUFFICIENT: "gray",
    NO_GAP: "green",
}
NOT_ADVICE = (
    "General information, not insurance or legal advice. The page shows what "
    "the documents of this workspace state and compares their lines by rules "
    "in code, not by AI. It does not know a policy's general terms (AVB) "
    "unless you added them, and it cannot see a policy you did not add."
)


# Session state: what the last click on "Mark as verified" or "Show again" did.
OVERLAP_NOTICE_KEY = "contracts_overlap_notice"


def _load() -> tuple[list[Contract], list[Finding], list[Finding]]:
    """The contracts, the findings to show, and the possible overlaps marked as verified."""
    sync_contracts()
    contracts = list_contracts()
    shown, verified = split_verified(coverage_findings(contracts, load_profile()))
    return contracts, shown, verified


def load_contracts() -> tuple[list[Contract], list[Finding]]:
    """The contracts of the open workspace, read where they were not yet, and what the comparison found.

    Possible overlaps marked as verified are left out.
    """
    contracts, shown, _ = _load()
    return contracts, shown


def _amount(value: str) -> str:
    return money(parse_amount(value)) or value


def fact_text(fact: Fact) -> tuple[str, str]:
    """(what a fact is, its value) in the user's language."""
    name, value = fact.name, fact.value
    if fact.kind == PARTY:
        return t(PARTY_LABELS[name]), value
    if fact.kind == REFERENCE:
        return t(name), value
    if fact.kind == DATE:
        return t(DATE_LABELS[name]), f"{date.fromisoformat(value):%d.%m.%Y}"
    if fact.kind == TERM:
        return t(TERM_LABELS[name]), value
    if fact.kind == COST:
        return t(COST_LABELS[name]), f"{_amount(value)} ({t(PERIOD_LABELS[fact.period])})"
    if fact.kind == COVER:
        return t("Insurance"), t(COVER_LABELS[name])
    if fact.kind == LIMIT:
        return t(RISK_LABELS[name]), _amount(value)
    if fact.kind == INCLUDED:
        return t(RISK_LABELS[name]), t("named as insured, no amount of its own")
    if fact.kind == DEDUCTIBLE:
        return t("Deductible"), value if value.endswith("%") else _amount(value)
    if fact.kind == EXCLUSION:
        return t(RISK_LABELS[name]), t("excluded")
    parts = [t(COVER_LABELS[name])]
    if value:
        parts.append(t("at least {amount}", amount=_amount(value)))
    parts.extend(t(RISK_LABELS[risk]) for risk in fact.risks)
    if fact.party:
        parts.append(t("obliges: {party}", party=t(PARTY_LABELS[fact.party])))
    return t("Insurance required"), " · ".join(parts)


def _show_source(document_id: str, page: int | None, quote: str, key: str) -> None:
    render_document_preview(document_id, page, quote, key=key, highlights=[quote])


def _render_source(document_id: str, filename: str, page: int | None, quote: str, key: str) -> None:
    text, link = st.columns([4, 1])
    text.caption(f"📄 {filename}: “{quote}”" if quote else f"📄 {filename}")
    if page:
        with link:
            source_link(
                t("Source: page {page}", page=page), key, partial(_show_source, document_id, page, quote, f"{key}_view")
            )


def _render_stated(held: Stated, key: str) -> None:
    label, value = fact_text(held.fact)
    st.markdown(f"**{label}**: {value}")
    _render_source(held.source.document_id, held.source.filename, held.fact.page, held.fact.quote, key)


def _render_group(title: str, stated: list[Stated], key: str, empty: str = "") -> None:
    if not stated and not empty:
        return
    st.markdown(f"##### {title}")
    if not stated:
        st.caption(empty)
    for position, held in enumerate(stated):
        _render_stated(held, f"{key}_{position}")


def _render_changes(contract: Contract, key: str) -> None:
    if len(contract.versions) < 2:
        return
    st.markdown(f"##### {t('Changes across versions')}")
    if not contract.changes:
        st.caption(t("The later documents state nothing that differs from the earlier ones."))
    for position, change in enumerate(contract.changes):
        held = change.new or change.old
        assert held is not None
        label, new = fact_text(change.new.fact) if change.new else (fact_text(held.fact)[0], "—")
        old = fact_text(change.old.fact)[1] if change.old else "—"
        day = change.version.applies_from
        when = f" ({day:%d.%m.%Y})" if day else ""
        st.markdown(f"**{t(CHANGE_LABELS[change.what])}** · {label}: {old} → **{new}**")
        _render_source(
            held.source.document_id,
            f"{change.version.filename}{when}",
            held.fact.page,
            held.fact.quote,
            f"{key}_change_{position}",
        )


def contract_title(contract: Contract) -> str:
    number = contract.number
    parts = [t(CONTRACT_TYPE_LABELS[contract.contract_type]), contract.other_party, number.fact.value if number else ""]
    return " · ".join(part for part in parts if part)


def _value(held: Stated | None) -> str:
    return fact_text(held.fact)[1] if held else ""


def contract_row(contract: Contract) -> dict[str, object]:
    """The row of a contract in the table of its group: what stands now, as of its last document."""
    number = contract.number
    if contract.is_insurance:
        row: dict[str, object] = {
            t("Insurance"): ", ".join(t(COVER_LABELS[cover]) for cover in contract.covers),
            t("Insurer"): contract.other_party,
            t("Policy number"): number.fact.value if number else "",
        }
    else:
        row = {
            t("Type"): t(CONTRACT_TYPE_LABELS[contract.contract_type]),
            t("Contract partner"): contract.other_party,
            t("Contract number"): number.fact.value if number else "",
        }
    row[t("Start")] = _value(contract.first(DATE, "start"))
    row[t("End or expiry")] = _value(contract.first(DATE, "end"))
    row[t("Period of notice")] = _value(contract.first(TERM, "notice_period"))
    if contract.is_insurance:
        row[t("Premium")] = _value(contract.first(COST, "premium"))
    else:
        row[t("Costs")] = "; ".join(": ".join(fact_text(held.fact)) for held in contract.of(COST))
    row[t("Documents")] = ", ".join(version.filename for version in contract.versions)
    row[t("Needs review")] = any(version.needs_review for version in contract.versions)
    return row


def _render_table(contracts: list[Contract], key: str) -> None:
    st.dataframe(
        [contract_row(contract) for contract in contracts],
        hide_index=True,
        width="stretch",
        key=key,
        column_config={
            t("Needs review"): st.column_config.CheckboxColumn(
                help=t("A document of the contract is marked “Needs review” in the inbox.")
            ),
        },
    )


def _render_contract(contract: Contract, position: int) -> None:
    key = f"contract_{position}"
    with st.expander(contract_title(contract)):
        for version in contract.versions:
            day = version.applies_from
            parts = [
                f"📄 {version.filename}",
                t(DOCUMENT_KIND_LABELS[version.document_kind]),
                t("applies from {date}", date=f"{day:%d.%m.%Y}") if day else "",
            ]
            st.caption(" · ".join(part for part in parts if part))
        if any(version.needs_review for version in contract.versions):
            st.warning(
                t("A document of this contract is marked “Needs review”. Check its category under Profile & inbox."),
                icon=":material/help:",
            )
        if contract.only_notices:
            st.warning(
                t("Only a change notice is here: what it does not mention is not known."), icon=":material/help:"
            )
        _render_group(t("Parties and references"), contract.of(PARTY) + contract.of(REFERENCE), f"{key}_who")
        _render_group(t("Dates and terms"), contract.of(DATE) + contract.of(TERM), f"{key}_when")
        _render_group(t("Recurring costs"), contract.of(COST), f"{key}_cost")
        if contract.is_insurance:
            _render_group(t("Insured"), contract.of(COVER), f"{key}_cover")
            _render_group(
                t("Coverage limits"),
                contract.of(LIMIT) + contract.of(INCLUDED),
                f"{key}_limit",
                t("No coverage limit is stated in these documents."),
            )
            _render_group(
                t("Deductibles"),
                contract.of(DEDUCTIBLE),
                f"{key}_deductible",
                t("No deductible is stated in these documents."),
            )
            _render_group(
                t("Exclusions"),
                contract.of(EXCLUSION),
                f"{key}_exclusion",
                t("No exclusion is stated in these documents. The general terms (AVB) can contain more."),
            )
        else:
            _render_group(t("Insurance requirements"), contract.of(REQUIREMENT), f"{key}_required")
        _render_changes(contract, key)


def _render_citation(citation: Citation, key: str) -> None:
    _render_source(citation.document_id, citation.filename, citation.page, citation.quote, key)


def _mark_verified(finding: Finding) -> None:
    try:
        mark_verified(finding)
    except database.Error as error:
        log_error("mark an overlap as verified", error)
        st.session_state[OVERLAP_NOTICE_KEY] = ("error", t("Could not save: {error}", error=error))
        return
    st.session_state[OVERLAP_NOTICE_KEY] = (
        "success",
        t("Marked as verified. The overlap is no longer shown among the findings."),
    )


def _show_again(identifier: str) -> None:
    try:
        show_again(identifier)
    except database.Error as error:
        log_error("show a verified overlap again", error)
        st.session_state[OVERLAP_NOTICE_KEY] = ("error", t("Could not save: {error}", error=error))
        return
    st.session_state[OVERLAP_NOTICE_KEY] = ("success", t("The overlap is shown among the findings again."))


def _render_finding(finding: Finding, position: int) -> None:
    with st.container(border=True):
        st.markdown(f":{_COLOURS[finding.status]}[**{t(STATUS_LABELS[finding.status])}**]")
        for line in describe(finding, t):
            st.markdown(line)
        st.caption(t(NOTES[finding.status]))
        for number, citation in enumerate(finding.citations):
            _render_citation(citation, f"finding_{position}_{number}")
        if finding.status == POSSIBLE_OVERLAP:
            st.button(
                t("Mark as verified"),
                key=f"overlap_verified_{overlap_id(finding)}",
                icon=":material/check_circle:",
                help=t(
                    "Click when you have compared the two policies. The overlap is then no longer "
                    "shown here; you can show it again under “Verified overlaps”."
                ),
                on_click=_mark_verified,
                args=(finding,),
            )


def _render_verified(verified: list[Finding]) -> None:
    """The possible overlaps marked as verified, each with a button to show it again."""
    if not verified:
        return
    with st.expander(t("Verified overlaps ({count})", count=len(verified)), icon=":material/check_circle:"):
        for finding in verified:
            identifier = overlap_id(finding)
            st.markdown(" ".join(describe(finding, t)))
            st.caption(" · ".join(f"📄 {citation.filename}" for citation in finding.citations))
            st.button(
                t("Show again"),
                key=f"overlap_show_again_{identifier}",
                icon=":material/undo:",
                on_click=_show_again,
                args=(identifier,),
            )


def render_contract_summary(contracts: list[Contract], findings: list[Finding]) -> None:
    """How many contracts and policies there are, and how many findings need a look."""
    found = counts(findings)
    first, second, third, fourth = st.columns(4)
    first.metric(t("Insurance policies"), sum(1 for contract in contracts if contract.is_insurance))
    second.metric(t("Other contracts"), sum(1 for contract in contracts if not contract.is_insurance))
    third.metric(
        t("Findings to check"),
        found[CONFIRMED_EXCLUSION] + found[POTENTIAL_GAP] + found[POSSIBLE_OVERLAP],
        help=t("Confirmed exclusions, potential gaps, and possible overlaps."),
    )
    fourth.metric(t("Insufficient information"), found[INSUFFICIENT])


def render_contracts_page() -> None:
    # Wide, so the tables and the figures side by side fit without being cut off.
    st.set_page_config(layout="wide")
    st.title(t("Contracts & insurance"))
    st.caption(t(NOT_ADVICE))
    try:
        contracts, findings, verified = _load()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if not contracts:
        st.info(
            t(
                "No contracts or policies yet. They appear here when you add a policy, "
                "a lease, or another contract under Profile & inbox."
            ),
            icon=":material/inbox:",
        )
        return
    render_contract_summary(contracts, findings)
    st.subheader(t("Findings"), anchor=False)
    notice = st.session_state.pop(OVERLAP_NOTICE_KEY, None)
    if notice:
        (st.success if notice[0] == "success" else st.error)(notice[1])
    if not findings and verified:
        st.caption(t("No finding is left to check: you marked the possible overlaps as verified."))
    elif not findings:
        st.caption(
            t(
                "Nothing to compare: no contract here states an insurance requirement, "
                "and no two policies are of the same kind."
            )
        )
    for position, finding in enumerate(findings):
        _render_finding(finding, position)
    _render_verified(verified)
    policies = [contract for contract in contracts if contract.is_insurance]
    others = [contract for contract in contracts if not contract.is_insurance]
    position = 0
    groups = ((t("Insurance policies"), policies, "policies"), (t("Other contracts"), others, "others"))
    for title, group, name in groups:
        if group:
            st.subheader(title, anchor=False)
            _render_table(group, f"contracts_table_{name}")
        for contract in group:
            _render_contract(contract, position)
            position += 1
    if any(version.document_kind == CHANGE_NOTICE for contract in contracts for version in contract.versions):
        st.caption(
            t(
                "Documents with the same policy or contract number are shown as one contract. "
                "A change notice replaces only what it states."
            )
        )
