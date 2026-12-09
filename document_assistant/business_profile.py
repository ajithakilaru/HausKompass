"""The business profile of a business workspace: its fields, checks, and history.

For a German Einzelunternehmen with at most five employees. Three things
that are often mixed up are kept as separate entries, none derived from
another: the legal form (Einzelunternehmen), the type of business
(Gewerbetreibender or Freiberufler), and the VAT arrangement
(Kleinunternehmerregelung, § 19 UStG: yes, no, or not known).

Everything here is what the user entered. Nothing is checked with an
authority, and a linked document supports an entry without proving it:
whoever uses the profile must say "according to your profile", never
"verified". The checks are about form only (five digits, a check digit, a
real date), done in code; no model is asked.

The profile is in the workspace's own encrypted database. Every save is a
new version, so the history is the versions themselves.
"""

import json
import re
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path

from document_assistant.document_store import (
    DATABASE_PATH,
    DocumentRecord,
    _connect,
    initialize_database,
    write_transaction,
)

LEGAL_FORM = "einzelunternehmen"
TRADE = "trade"
FREELANCE = "freelance"
BUSINESS_TYPES = (TRADE, FREELANCE)
YES = "yes"
NO = "no"
UNKNOWN = "unknown"
ANSWERS = (YES, NO, UNKNOWN)
MOST_EMPLOYEES = 5
LONGEST_TEXT = 120
EARLIEST_START = date(1900, 1, 1)

# What the choices are called; translated where they are shown.
LEGAL_FORM_LABEL = "Einzelunternehmen (sole proprietorship)"
TYPE_LABELS = {
    TRADE: "Gewerbetreibender (trade or craft)",
    FREELANCE: "Freiberufler (liberal profession)",
}
ANSWER_LABELS = {YES: "Yes", NO: "No", UNKNOWN: "I don't know"}

# What is wrong with an entry; translated where it is shown.
NEEDED = "This field is needed."
CHOOSE = "Choose one."
TOO_LONG = f"Keep it under {LONGEST_TEXT} characters."
BAD_POSTAL_CODE = "A German postal code has 5 digits."
BAD_DATE = "Enter a valid date, not before 1900."
BAD_VAT_ID = "A German VAT ID is DE followed by 9 digits."
VAT_ID_TYPO = "This VAT ID has a typing error: its check digit does not fit."
BAD_TAX_NUMBER = "A German tax number has 10, 11, or 13 digits."
BAD_EMAIL = "Enter an e-mail address such as name@example.org."
BAD_PHONE = "Enter a phone number with at least 6 digits."
BAD_EMPLOYEES = f"Enter a whole number from 0 to {MOST_EMPLOYEES}."
PROBLEMS = (
    NEEDED,
    CHOOSE,
    TOO_LONG,
    BAD_POSTAL_CODE,
    BAD_DATE,
    BAD_VAT_ID,
    VAT_ID_TYPO,
    BAD_TAX_NUMBER,
    BAD_EMAIL,
    BAD_PHONE,
    BAD_EMPLOYEES,
)


@dataclass(frozen=True)
class BusinessProfile:
    owner_name: str = ""
    # Empty when the owner works under their own name.
    business_name: str = ""
    street: str = ""
    postal_code: str = ""
    city: str = ""
    activity: str = ""
    legal_form: str = LEGAL_FORM
    # TRADE or FREELANCE; says nothing about VAT.
    business_type: str = ""
    # ISO date; empty when not known.
    start_date: str = ""
    # Kleinunternehmerregelung, § 19 UStG: one of ANSWERS.
    small_business: str = UNKNOWN
    vat_id: str = ""
    tax_number: str = ""
    email: str = ""
    phone: str = ""
    employees: int | None = None
    # Of a Gewerbetreibender only.
    trade_registered_on: str = ""
    commercial_register: str = ""
    # Of a Freiberufler only.
    professional_chamber: str = ""
    # A made-up profile for demonstrations, not a business.
    fictional: bool = False


@dataclass(frozen=True)
class ProfileField:
    name: str
    # In English; translated where it is shown.
    label: str
    required: bool = False
    # The type of business the field belongs to; None for every type.
    only_for: str | None = None
    # Identifies the owner or the business: masked before any model sees it.
    sensitive: bool = False


FIELDS: tuple[ProfileField, ...] = (
    ProfileField("legal_form", "Legal form", required=True),
    ProfileField("business_type", "Type of business", required=True),
    ProfileField("owner_name", "Owner's full name", required=True, sensitive=True),
    ProfileField("business_name", "Business or trading name", sensitive=True),
    ProfileField("street", "Street and house number", required=True, sensitive=True),
    ProfileField("postal_code", "Postal code", required=True, sensitive=True),
    ProfileField("city", "City", required=True, sensitive=True),
    ProfileField("activity", "Business activity or industry", required=True),
    ProfileField("start_date", "Business start date"),
    ProfileField("trade_registered_on", "Trade registered on (Gewerbeanmeldung)", only_for=TRADE),
    ProfileField("commercial_register", "Entered in the commercial register (e. K.)", only_for=TRADE),
    ProfileField("professional_chamber", "Professional chamber", only_for=FREELANCE),
    ProfileField(
        "small_business", "Small-business rule (Kleinunternehmerregelung, § 19 UStG)", required=True
    ),
    ProfileField("vat_id", "VAT ID (USt-IdNr.)", sensitive=True),
    ProfileField("tax_number", "Tax number (Steuernummer)", sensitive=True),
    ProfileField("email", "Business e-mail", sensitive=True),
    ProfileField("phone", "Phone", sensitive=True),
    ProfileField("employees", "Number of employees", required=True),
)
FIELD_BY_NAME = {field.name: field for field in FIELDS}
assert {field.name for field in FIELDS} == {field.name for field in fields(BusinessProfile)} - {"fictional"}

_POSTAL_CODE = re.compile(r"\d{5}")
_VAT_ID = re.compile(r"DE\d{9}")
_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(\.[^@\s.]+)+")
_PHONE = re.compile(r"\+?[\d\s()/-]+")


def fields_for(business_type: str) -> list[ProfileField]:
    """The fields that apply to a type of business, in the order they are asked."""
    return [field for field in FIELDS if field.only_for in (None, business_type)]


def _one_line(text: object) -> str:
    return " ".join(str(text or "").split())


def normalized(profile: BusinessProfile) -> BusinessProfile:
    """The profile as it is stored: tidy, and without entries of the other type."""
    values = {
        field.name: _one_line(getattr(profile, field.name))
        for field in FIELDS
        if field.name != "employees"
    }
    values["vat_id"] = re.sub(r"[\s.]", "", values["vat_id"]).upper()
    values["email"] = values["email"].lower()
    for field in FIELDS:
        if field.only_for and field.only_for != values["business_type"]:
            values[field.name] = ""
    if values["business_type"] == TRADE and not values["commercial_register"]:
        values["commercial_register"] = UNKNOWN
    tidy = asdict(profile) | values
    return BusinessProfile(**tidy)


def _is_date(text: str) -> bool:
    try:
        return date.fromisoformat(text) >= EARLIEST_START
    except ValueError:
        return False


def vat_id_check_digit_fits(vat_id: str) -> bool:
    """The check digit of a German VAT ID (ISO 7064, MOD 11,10)."""
    digits = [int(character) for character in vat_id[2:]]
    product = 10
    for digit in digits[:8]:
        total = (digit + product) % 10 or 10
        product = (2 * total) % 11
    return (11 - product) % 10 == digits[8]


def validate(profile: BusinessProfile) -> dict[str, str]:
    """What is wrong with each entry, by field name; empty when the form is right.

    A profile that passes is well-formed, not confirmed: no number is
    looked up anywhere.
    """
    profile = normalized(profile)
    problems: dict[str, str] = {}
    if profile.legal_form != LEGAL_FORM:
        problems["legal_form"] = CHOOSE
    if profile.business_type not in BUSINESS_TYPES:
        problems["business_type"] = CHOOSE
    if profile.small_business not in ANSWERS:
        problems["small_business"] = CHOOSE
    if profile.business_type == TRADE and profile.commercial_register not in ANSWERS:
        problems["commercial_register"] = CHOOSE
    for field in fields_for(profile.business_type):
        value = getattr(profile, field.name)
        if field.name in problems or field.name == "employees":
            continue
        if field.required and not value:
            problems[field.name] = NEEDED
        elif len(value) > LONGEST_TEXT:
            problems[field.name] = TOO_LONG
    if profile.postal_code and not _POSTAL_CODE.fullmatch(profile.postal_code):
        problems["postal_code"] = BAD_POSTAL_CODE
    for name in ("start_date", "trade_registered_on"):
        if getattr(profile, name) and not _is_date(getattr(profile, name)):
            problems[name] = BAD_DATE
    if profile.vat_id:
        if not _VAT_ID.fullmatch(profile.vat_id):
            problems["vat_id"] = BAD_VAT_ID
        elif not vat_id_check_digit_fits(profile.vat_id):
            problems["vat_id"] = VAT_ID_TYPO
    if profile.tax_number and (
        not re.fullmatch(r"[\d\s/]+", profile.tax_number)
        or len(re.sub(r"\D", "", profile.tax_number)) not in (10, 11, 13)
    ):
        problems["tax_number"] = BAD_TAX_NUMBER
    if profile.email and not _EMAIL.fullmatch(profile.email):
        problems["email"] = BAD_EMAIL
    if profile.phone and (
        not _PHONE.fullmatch(profile.phone) or len(re.sub(r"\D", "", profile.phone)) < 6
    ):
        problems["phone"] = BAD_PHONE
    employees = profile.employees
    if isinstance(employees, bool) or not isinstance(employees, int):
        problems["employees"] = NEEDED if employees is None else BAD_EMPLOYEES
    elif not 0 <= employees <= MOST_EMPLOYEES:
        problems["employees"] = BAD_EMPLOYEES
    return problems


class ProfileError(ValueError):
    """The profile cannot be saved; problems says what is wrong with which field."""

    def __init__(self, problems: dict[str, str]) -> None:
        super().__init__("; ".join(f"{name}: {problem}" for name, problem in problems.items()))
        self.problems = problems


@dataclass(frozen=True)
class ProfileVersion:
    version: int
    saved_at: str
    profile: BusinessProfile


def _from_json(text: str) -> BusinessProfile:
    saved = json.loads(text)
    known = {field.name for field in fields(BusinessProfile)}
    # A later version of the app may have saved entries this one does not know.
    return BusinessProfile(**{name: value for name, value in saved.items() if name in known})


def profile_history(database_path: Path = DATABASE_PATH) -> list[ProfileVersion]:
    """Every saved version of the profile, the oldest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            "SELECT version, saved_at, profile_json FROM business_profile_versions ORDER BY version"
        ).fetchall()
    return [ProfileVersion(row["version"], row["saved_at"], _from_json(row["profile_json"])) for row in rows]


def load_profile(database_path: Path = DATABASE_PATH) -> BusinessProfile | None:
    """The profile as last saved; None while the workspace has none."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT profile_json FROM business_profile_versions ORDER BY version DESC LIMIT 1"
        ).fetchone()
    return _from_json(row["profile_json"]) if row else None


def save_profile(
    profile: BusinessProfile,
    database_path: Path = DATABASE_PATH,
    now: datetime | None = None,
) -> bool:
    """Save the profile as a new version; False when nothing has changed.

    Raises ProfileError, and saves nothing, when an entry is not well-formed.
    """
    profile = normalized(profile)
    problems = validate(profile)
    if problems:
        raise ProfileError(problems)
    if load_profile(database_path) == profile:
        return False
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "INSERT INTO business_profile_versions (saved_at, profile_json) VALUES (?, ?)",
            (
                (now or datetime.now(UTC)).isoformat(timespec="seconds"),
                json.dumps(asdict(profile), ensure_ascii=False),
            ),
        )
    return True


def changed_fields(before: BusinessProfile | None, after: BusinessProfile) -> list[str]:
    """The names of the fields that differ, in the order of the form."""
    if before is None:
        return [field.name for field in FIELDS if getattr(after, field.name) not in ("", None)]
    return [
        field.name for field in FIELDS if getattr(before, field.name) != getattr(after, field.name)
    ]


class ProfileLinkError(ValueError):
    """A document cannot be linked to this entry."""


def link_document(field: str, document_id: str, database_path: Path = DATABASE_PATH) -> None:
    """Note that a saved document of this workspace supports an entry.

    Only a document saved in the same database can be linked, so a link
    never points into another workspace.
    """
    if field not in FIELD_BY_NAME:
        raise ProfileLinkError("The profile has no such entry.")
    initialize_database(database_path)
    with write_transaction(database_path) as connection:
        # The document cannot be deleted between the check and the link.
        saved = connection.execute(
            "SELECT 1 FROM documents WHERE document_id = ?", (document_id,)
        ).fetchone()
        if saved is None:
            raise ProfileLinkError("This document is not saved in this workspace.")
        connection.execute(
            """
            INSERT OR IGNORE INTO business_profile_documents (field, document_id, linked_at)
            VALUES (?, ?, ?)
            """,
            (field, document_id, datetime.now(UTC).isoformat(timespec="seconds")),
        )


def unlink_document(field: str, document_id: str, database_path: Path = DATABASE_PATH) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "DELETE FROM business_profile_documents WHERE field = ? AND document_id = ?",
            (field, document_id),
        )


def linked_documents(database_path: Path = DATABASE_PATH) -> dict[str, list[DocumentRecord]]:
    """The saved documents linked to each entry, by field name.

    A link to a document that was deleted since is left out.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT link.field, document.document_id, document.filename, document.category,
                   document.summary, document.saved_at
            FROM business_profile_documents AS link
            JOIN documents AS document ON document.document_id = link.document_id
            ORDER BY link.linked_at, document.filename
            """
        ).fetchall()
    linked: dict[str, list[DocumentRecord]] = {}
    for row in rows:
        record = dict(row)
        linked.setdefault(record.pop("field"), []).append(DocumentRecord(**record))
    return linked


def sensitive_values(profile: BusinessProfile) -> list[str]:
    """The entries that identify the owner or the business.

    For the masking that runs before any text is sent to the AI model:
    these must be replaced by placeholders like other personal data.
    """
    values = [getattr(profile, field.name) for field in FIELDS if field.sensitive]
    return [value for value in values if value]


def model_context(profile: BusinessProfile) -> str:
    """What a prompt may say about the business, without anything that identifies it.

    For document classification, invoice extraction, form filling, and
    questions. The heading says where it comes from: the user, unverified.
    The activity is the user's own words and is to be given as data.
    """
    answers = {YES: "applies", NO: "does not apply", UNKNOWN: "not known"}
    lines = [
        "Business profile (entered by the user; not officially verified):",
        "- Legal form: Einzelunternehmen (sole proprietorship)",
        f"- Type of business: {TYPE_LABELS[profile.business_type].split(' (')[0]}",
        f"- Activity: {profile.activity}",
        f"- Business start: {profile.start_date or 'not stated'}",
        f"- Kleinunternehmerregelung (§ 19 UStG): {answers[profile.small_business]}",
        f"- Employees: {profile.employees}",
        f"- VAT ID on file: {'yes' if profile.vat_id else 'no'}",
        f"- Tax number on file: {'yes' if profile.tax_number else 'no'}",
    ]
    if profile.fictional:
        lines.append("- This is a fictional example profile.")
    return "\n".join(lines)


def fictional_profile() -> BusinessProfile:
    """A made-up Einzelunternehmen for demonstrations.

    Nothing in it belongs to anyone: an example name, a street and town
    that do not exist, a domain reserved for examples, a phone number from
    the range set aside for films, and numbers that are only well-formed.
    """
    return BusinessProfile(
        owner_name="Mara Beispiel",
        business_name="Beispiel Übersetzungen",
        street="Musterstraße 12",
        postal_code="12345",
        city="Musterstadt",
        activity="Translations (English and German)",
        business_type=FREELANCE,
        start_date="2024-03-01",
        small_business=YES,
        vat_id="DE123456788",
        tax_number="00/000/00000",
        email="kontakt@beispiel-uebersetzungen.example",
        phone="030 23125 014",
        employees=0,
        fictional=True,
    )
