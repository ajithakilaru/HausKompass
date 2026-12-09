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
confirmed that document in the inbox or linked it to the profile.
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
    NO,
    UNKNOWN,
    YES,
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
# A label and its value, as letters write them ("Betriebsstätte: Musterweg 3")
# or as the GewA 1 form does: a numbered field ("11 Anschrift der
# Betriebsstätte:") with the value on the line below.
_LABEL = re.compile(r"^(?:(\d{1,2})\s+)?([^\W\d][^:]{0,60}?)\s*:\s*(.*)$")
# "Neue Anschrift der Betriebsstätte" of a Gewerbeummeldung too; never its "bisherige".
_SITE = re.compile(r"^(?:neue )?(?:anschrift der )?(?:betriebsstätte|betriebssitz)$", re.IGNORECASE)
# A Gewerbeummeldung marks what stays the same.
_UNCHANGED = re.compile(r"^unverändert\s*:\s*", re.IGNORECASE)
_ACTIVITY = re.compile(r"^(?:angemeldete tätigkeit|tätigkeit)$", re.IGNORECASE)
_START = re.compile(r"^beginn der (?:angemeldeten )?tätigkeit$", re.IGNORECASE)
_RECEIVED = re.compile(r"^(?:eingang der anmeldung|datum der anmeldung)$", re.IGNORECASE)
_TRADING_NAME = re.compile(r"^betriebsbezeichnung$", re.IGNORECASE)
_REGISTER = re.compile(r"^(?:handwerksrolle\s*/\s*)?handelsregister$", re.IGNORECASE)
# Fields of the form whose labels are words other letters use too: only
# numbered, so the office's own phone and e-mail in the letterhead are not taken.
_FORM_FIELDS = {"name": "last_name", "vorname": "first_names", "telefon": "phone", "e-mail": "email"}
# "Betriebsinhaberin: Anna Weber, geboren am …" of a Gewerbeummeldung.
_OWNER = re.compile(r"^betriebsinhaber(?:in)?$", re.IGNORECASE)
_SALUTATION = re.compile(r"^(?:frau|herrn?)\s+", re.IGNORECASE)
_TAX_NUMBER_LABEL = re.compile(r"^steuernummer$", re.IGNORECASE)
_TAX_NUMBER = re.compile(r"\d[\d/ ]{8,16}\d")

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
        # "I don't know" is no answer for a form: the field asks for one.
        "commercial_register": "" if profile.commercial_register == UNKNOWN else profile.commercial_register,
        "today": f"{today:%d.%m.%Y}",
    }
    return {name: [Candidate(value, PROFILE_SOURCE, confirmed=True)] for name, value in values.items() if value}


def _text_of(document_id: str, database_path: Path) -> str:
    saved = get_document(document_id, database_path)
    try:
        return extract_pdf_text(saved.pdf_bytes) if saved else ""
    except PdfDocumentError:
        return ""


def labelled_values(text: str) -> list[tuple[int, str, str, bool, str]]:
    """(page, label, value, numbered, quote) of every "Label: value" in a text.

    A label without a value on its line takes the next line, as the fields
    of a form do; a value that goes on in brackets or in lower case takes
    the line after it too.
    """
    lines = _lines(text)
    found = []
    for index, (page, line) in enumerate(lines):
        match = _LABEL.match(line)
        if match is None:
            continue
        number, label, value = match.groups()
        quote = line
        if not value:
            following = lines[index + 1][1] if index + 1 < len(lines) else ""
            if not following or _LABEL.match(following):
                continue
            value, quote = following, f"{line} {following}"
            if index + 2 < len(lines):
                more = lines[index + 2][1]
                if more[:1] == "(" or more[:1].islower():
                    value, quote = f"{value} {more}", f"{quote} {more}"
        value = _UNCHANGED.sub("", value.strip())
        # A blank form has lines or dots where the values go.
        if any(character.isalnum() for character in value):
            found.append((page, label.strip(), value, number is not None, quote))
    return found


def registration_facts(document: BusinessDocument, text: str, confirmed: bool) -> Facts:
    """What a Gewerbeanmeldung states: premises, activity, start, and whom it is about."""
    facts: Facts = {}

    def add(name: str, value: str, page: int | None, quote: str) -> None:
        if value:
            facts.setdefault(name, []).append(
                Candidate(value, document.filename, document.document_id, page, quote, confirmed)
            )

    form: dict[str, tuple[str, int, str]] = {}
    for page, label, value, numbered, quote in labelled_values(text):
        if _SITE.match(label):
            add("site_address", value, page, quote)
            if parts := split_address(value):
                for name, part in zip(("site_street", "site_postal_code", "site_city"), parts, strict=True):
                    add(name, part, page, quote)
        elif _ACTIVITY.match(label):
            add("activity", value, page, quote)
        elif _START.match(label) and (days := written_dates(value)):
            add("start_date", f"{days[0]:%d.%m.%Y}", page, quote)
        elif _RECEIVED.match(label) and (days := written_dates(value)):
            add("trade_registered_on", f"{days[0]:%d.%m.%Y}", page, quote)
        elif _TRADING_NAME.match(label):
            add("business_name", value, page, quote)
        elif _OWNER.match(label) and "owner" not in form:
            form["owner"] = (value.split(",")[0].strip(), page, quote)
        elif _REGISTER.match(label):
            add("commercial_register", NO if "nicht" in value.lower() else YES, page, quote)
        elif numbered and (field := _FORM_FIELDS.get(label.lower())) and field not in form:
            form[field] = (value, page, quote)
    for field in ("phone", "email"):
        if field in form:
            add(field, *form[field])
    if "last_name" in form:
        # The person who registered the trade, as the form names them.
        last, page, quote = form["last_name"]
        first = form.get("first_names", ("", page, ""))[0]
        add("owner_name", f"{first} {last}".strip(), page, quote)
        add("owner_first_names", first, page, quote)
        add("owner_last_name", last, page, quote)
        return facts
    owner_page: int | None
    if "owner" in form:
        owner, owner_page, owner_quote = form["owner"]
    elif recipient := document.metadata.recipient:
        # Whom the letter is addressed to, without "Frau" or "Herrn".
        owner = _SALUTATION.sub("", recipient.value).strip()
        owner_page, owner_quote = recipient.page, recipient.quote
    else:
        return facts
    first, last = split_name(owner)
    add("owner_name", owner, owner_page, owner_quote)
    add("owner_first_names", first, owner_page, owner_quote)
    add("owner_last_name", last, owner_page, owner_quote)
    return facts


def tax_number_facts(document: BusinessDocument, text: str, confirmed: bool) -> Facts:
    """The tax number a letter of the tax office gives, with the value on its line or the next."""
    found = []
    for page, label, value, _, quote in labelled_values(text):
        if _TAX_NUMBER_LABEL.match(label) and (match := _TAX_NUMBER.search(value)):
            number = match.group(0).strip()
            if len(re.sub(r"\D", "", number)) in (10, 11, 13):
                found.append(Candidate(number, document.filename, document.document_id, page, quote, confirmed))
    return {"tax_number": found} if found else {}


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


def document_as_of(documents: list[BusinessDocument]) -> dict[str, str]:
    """The latest date each document states, as ISO text; when it was added if it states none."""
    as_of = {}
    for document in documents:
        days = [day for value in document.metadata.dates for day in written_dates(value.value)]
        as_of[document.document_id] = max(days).isoformat() if days else document.added_at[:10]
    return as_of


def newest_registration(facts: Facts, registrations: dict[str, str]) -> Facts:
    """Of what several registration documents state for a fact, what the newest of them states.

    registrations are the dates of the registration documents (document_as_of).
    A Gewerbeummeldung says what holds now: the address the earlier
    Gewerbeanmeldung names is replaced, not in conflict with it. A value of
    a document a person confirmed is always kept.
    """
    for name, candidates in facts.items():
        older = [
            candidate for candidate in candidates if candidate.document_id in registrations and not candidate.confirmed
        ]
        if len({candidate.document_id for candidate in older}) < 2:
            continue
        newest = max(registrations[candidate.document_id] for candidate in older)
        facts[name] = [
            candidate
            for candidate in candidates
            if candidate not in older or registrations[candidate.document_id] == newest
        ]
    return facts


def document_facts(database_path: Path = DATABASE_PATH) -> Facts:
    """What the business documents and the policies of the open workspace state."""
    facts: Facts = {}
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
            from_references = _reference_facts(document, "Tax number", "tax_number", confirmed)
            text = "" if from_references else _text_of(document.document_id, database_path)
            merge(from_references or tax_number_facts(document, text, confirmed))
    merge(_policy_facts(database_path))
    registrations = [
        document for document in list_business_documents(database_path) if document.category == REGISTRATION
    ]
    return newest_registration(facts, document_as_of(registrations))


def gather_facts(today: date | None = None, database_path: Path = DATABASE_PATH) -> Facts:
    """Every fact the open workspace has for its forms, the profile's first."""
    today = today or date.today()
    profile = load_profile(database_path)
    facts: Facts = (
        profile_facts(profile, today) if profile else {"today": [Candidate(f"{today:%d.%m.%Y}", "", confirmed=True)]}
    )
    for name, candidates in document_facts(database_path).items():
        facts.setdefault(name, []).extend(candidates)
    return facts
