"""What is known about the business, for its forms: each value with its source.

The facts come from three places in the open workspace, and from nowhere
else:

- The business profile: what the user entered. Counted as confirmed,
  because a person typed it; it is still "according to your profile",
  not officially verified.
- The Gewerbeanmeldung among the business documents: the address of the
  premises, the registered activity, and its start, read from the lines
  that name them.
- Other business documents: the IBAN a bank record names, the tax number
  a letter of the tax office names, and insurer and policy number of the
  policies (contracts.py).

A value from a document counts as confirmed only when a person has
confirmed that document on the Inbox page or linked it to the profile.
Otherwise the form asks for confirmation before it uses the value.

Nothing is derived that no source states. There is no home address, no
date of birth, and no tax identification number here, because neither
the profile nor these documents hold them; a form that needs them asks
the person. The owner's name and the trading name are separate facts.
"""

import re
from datetime import date
from pathlib import Path

from document_assistant.business_classifier import _lines
from document_assistant.business_documents import (
    BANK,
    CONFIRMED,
    REGISTRATION,
    TAX_OFFICE,
    BusinessDocument,
    list_business_documents,
)
from document_assistant.business_forms import Candidate
from document_assistant.business_profile import (
    LEGAL_FORM_LABEL,
    BusinessProfile,
    linked_documents,
    load_profile,
)
from document_assistant.contracts import PARTY, list_contracts
from document_assistant.document_store import DATABASE_PATH, get_document
from document_assistant.form_filling import split_address, split_name
from document_assistant.invoices import written_dates
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text

# The source of a value the user entered in the profile; translated where it is shown.
PROFILE_SOURCE = "Business profile"
_SITE = re.compile(r"^(?:anschrift der )?(?:betriebsstätte|betriebssitz)\s*:\s*(\S.*)$", re.IGNORECASE)
_ACTIVITY = re.compile(r"^(?:angemeldete tätigkeit|tätigkeit)\s*:\s*(\S.*)$", re.IGNORECASE)
_START = re.compile(r"beginn der (?:angemeldeten )?tätigkeit", re.IGNORECASE)

Facts = dict[str, list[Candidate]]


def _day(iso: str) -> str:
    return f"{date.fromisoformat(iso):%d.%m.%Y}" if iso else ""


def profile_facts(profile: BusinessProfile, today: date) -> Facts:
    """What the profile says, by fact."""
    first, last = split_name(profile.owner_name)
    address = (
        f"{profile.street}, {profile.postal_code} {profile.city}"
        if profile.street and profile.postal_code and profile.city
        else ""
    )
    values = {
        "owner_name": profile.owner_name,
        "owner_first_names": first,
        "owner_last_name": last,
        # Empty when the owner works under their own name: then there is no trading name.
        "business_name": profile.business_name,
        "legal_form": LEGAL_FORM_LABEL.split(" (")[0],
        "site_address": address,
        "site_street": profile.street,
        "site_postal_code": profile.postal_code,
        "site_city": profile.city,
        "activity": profile.activity,
        "start_date": _day(profile.start_date),
        "tax_number": profile.tax_number,
        "vat_id": profile.vat_id,
        "email": profile.email,
        "phone": profile.phone,
        "small_business": profile.small_business,
        "commercial_register": profile.commercial_register,
        "today": f"{today:%d.%m.%Y}",
    }
    return {name: [Candidate(value, PROFILE_SOURCE, confirmed=True)] for name, value in values.items() if value}


def _text_of(document_id: str, database_path: Path) -> str:
    saved = get_document(document_id, database_path)
    try:
        return extract_pdf_text(saved.pdf_bytes) if saved else ""
    except PdfDocumentError:
        return ""


def registration_facts(document: BusinessDocument, text: str, confirmed: bool) -> Facts:
    """What a Gewerbeanmeldung states: premises, activity, start, and whom it is addressed to."""
    facts: Facts = {}

    def add(name: str, value: str, page: int | None, quote: str) -> None:
        if value:
            facts.setdefault(name, []).append(
                Candidate(value, document.filename, document.document_id, page, quote, confirmed)
            )

    for page, line in _lines(text):
        if match := _SITE.match(line):
            address = match.group(1).strip()
            add("site_address", address, page, line)
            if parts := split_address(address):
                for name, part in zip(("site_street", "site_postal_code", "site_city"), parts, strict=True):
                    add(name, part, page, line)
        elif match := _ACTIVITY.match(line):
            add("activity", match.group(1).strip(), page, line)
        elif _START.search(line) and (days := written_dates(line)):
            add("start_date", f"{days[0]:%d.%m.%Y}", page, line)
    recipient = document.metadata.recipient
    if recipient:
        first, last = split_name(recipient.value)
        add("owner_name", recipient.value, recipient.page, recipient.quote)
        add("owner_first_names", first, recipient.page, recipient.quote)
        add("owner_last_name", last, recipient.page, recipient.quote)
    return facts


def _reference_facts(document: BusinessDocument, label: str, fact: str, confirmed: bool) -> Facts:
    found = [
        Candidate(value.value, document.filename, document.document_id, value.page, value.quote, confirmed)
        for value in document.metadata.references
        if value.label == label
    ]
    return {fact: found} if found else {}


def _policy_facts(database_path: Path) -> Facts:
    facts: Facts = {}
    for contract in list_contracts(database_path):
        if not contract.is_insurance:
            continue
        number = contract.number
        for name, held in (
            ("policy_number", number),
            ("insurer", contract.first(PARTY, "insurer")),
            ("policyholder", contract.first(PARTY, "policyholder")),
        ):
            if held:
                facts.setdefault(name, []).append(
                    Candidate(
                        held.fact.value,
                        held.source.filename,
                        held.source.document_id,
                        held.fact.page,
                        held.fact.quote,
                        # A policy is a document like any other: its values wait for a person.
                        confirmed=False,
                    )
                )
    return facts


def gather_facts(today: date | None = None, database_path: Path = DATABASE_PATH) -> Facts:
    """Every fact the open workspace has for its forms, the profile's first."""
    today = today or date.today()
    profile = load_profile(database_path)
    facts: Facts = (
        profile_facts(profile, today) if profile else {"today": [Candidate(f"{today:%d.%m.%Y}", "", confirmed=True)]}
    )
    linked = {record.document_id for records in linked_documents(database_path).values() for record in records}

    def merge(more: Facts) -> None:
        for name, candidates in more.items():
            facts.setdefault(name, []).extend(candidates)

    for document in list_business_documents(database_path):
        confirmed = document.review_status == CONFIRMED or document.document_id in linked
        if document.category == REGISTRATION:
            merge(registration_facts(document, _text_of(document.document_id, database_path), confirmed))
        elif document.category == BANK:
            merge(_reference_facts(document, "IBAN", "iban", confirmed))
        elif document.category == TAX_OFFICE:
            merge(_reference_facts(document, "Tax number", "tax_number", confirmed))
    merge(_policy_facts(database_path))
    return facts
