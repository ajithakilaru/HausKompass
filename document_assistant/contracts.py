"""The contracts and insurance policies of a business workspace.

A business document of a contract category (a liability or property
policy, a commercial lease, a supplier contract, a subscription) gets a
row here with what was read from it (contract_reading.py): parties,
references, dates, terms, recurring costs, and, for a policy, the
coverage limits, deductibles, and exclusions it states. Every such fact
keeps the page and the line it was read from.

Documents that name the same policy or contract number are one contract
in several versions: the policy, then its change notices. replay() goes
through them in order and gives what is stated now and what changed
from one version to the next.

Only what a document states is kept. A policy's general terms (AVB) are
usually a separate document; an exclusion that stands only there is not
known here unless that document was added too.
"""

import json
import re
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

from document_assistant.business_documents import (
    COMMERCIAL_RENT,
    CONTRACT,
    LIABILITY_INSURANCE,
    NEEDS_REVIEW,
    PROPERTY_INSURANCE,
    SUBSCRIPTION,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database
from document_assistant.insurance_review import reference_key

# Raised when the rules of contract_reading.py change what is read; rows
# read by earlier rules are then read again.
READER_VERSION = 1

# The kind of contract follows the category of the business document.
LIABILITY = "liability"
PROPERTY = "property"
LEASE = "lease"
SERVICE = "service"
SUBSCRIBED = "subscription"
TYPE_OF_CATEGORY = {
    LIABILITY_INSURANCE: LIABILITY,
    PROPERTY_INSURANCE: PROPERTY,
    COMMERCIAL_RENT: LEASE,
    CONTRACT: SERVICE,
    SUBSCRIPTION: SUBSCRIBED,
}
CONTRACT_CATEGORIES = tuple(TYPE_OF_CATEGORY)
INSURANCE_TYPES = (LIABILITY, PROPERTY)
# In English; translated where they are shown.
CONTRACT_TYPE_LABELS = {
    LIABILITY: "Liability insurance",
    PROPERTY: "Commercial property insurance",
    LEASE: "Commercial rental agreement",
    SERVICE: "Supplier or service contract",
    SUBSCRIBED: "Subscription",
}

# What a document is within its contract.
ORIGINAL = "original"
CHANGE_NOTICE = "change_notice"
DOCUMENT_KIND_LABELS = {ORIGINAL: "Policy or contract", CHANGE_NOTICE: "Change notice"}

# The kinds of fact read from a document.
PARTY = "party"
REFERENCE = "reference"
DATE = "date"
TERM = "term"
COST = "cost"
COVER = "cover"
LIMIT = "limit"
INCLUDED = "included"
DEDUCTIBLE = "deductible"
EXCLUSION = "exclusion"
REQUIREMENT = "requirement"

PARTY_LABELS = {
    "insurer": "Insurer",
    "policyholder": "Policyholder",
    "landlord": "Landlord",
    "tenant": "Tenant",
    "client": "Client (Auftraggeber)",
    "contractor": "Contractor (Auftragnehmer)",
    "provider": "Provider",
    "customer": "Customer",
    "sender": "Sender",
    "recipient": "Recipient",
}
DATE_LABELS = {
    "start": "Start",
    "end": "End or expiry",
    "effective": "Changes apply from",
    "document_date": "Date of the document",
}
TERM_LABELS = {
    "renewal": "Renews by",
    "notice_period": "Period of notice",
    "minimum_term": "Minimum term",
}
COST_LABELS = {
    "premium": "Premium",
    "rent": "Rent",
    "service_charges": "Service charges",
    "fee": "Fee or price",
    "deposit": "Deposit",
}
PERIOD_LABELS = {
    "monthly": "per month",
    "quarterly": "per quarter",
    "half_yearly": "per half-year",
    "yearly": "per year",
    "once": "once",
    "": "period not stated",
}

# What an insurance is for. A policy states one or more; a contract can require one.
BUSINESS_LIABILITY = "business_liability"
PROFESSIONAL_LIABILITY = "professional_liability"
ANY_LIABILITY = "any_liability"
ANY_PROPERTY = "any_property"
UNSPECIFIED = "unspecified"
COVER_LABELS = {
    BUSINESS_LIABILITY: "Business liability insurance (Betriebshaftpflicht)",
    PROFESSIONAL_LIABILITY: "Professional liability insurance (Berufshaftpflicht)",
    "glass": "Glass insurance (Glasversicherung)",
    "contents": "Business contents insurance (Inhaltsversicherung)",
    "building": "Building insurance (Gebäudeversicherung)",
    "business_interruption": "Business interruption insurance (Betriebsunterbrechung)",
    "electronics": "Electronics insurance (Elektronikversicherung)",
    ANY_LIABILITY: "Liability insurance",
    ANY_PROPERTY: "Commercial property insurance",
    UNSPECIFIED: "Insurance (kind not named)",
}
_LIABILITY_COVERS = {BUSINESS_LIABILITY, PROFESSIONAL_LIABILITY, ANY_LIABILITY}
_PROPERTY_COVERS = {"glass", "contents", "building", "business_interruption", "electronics", ANY_PROPERTY}

# What can be insured, excluded, or required. GENERAL is a limit no risk is named for.
GENERAL = "general"
OTHER_RISK = "other"
RISK_LABELS = {
    "personal_injury": "Personal injury (Personenschäden)",
    "property_damage": "Property damage (Sachschäden)",
    "financial_loss": "Financial loss (Vermögensschäden)",
    "rented_property": "Damage to rented premises (Mietsachschäden)",
    "key_loss": "Loss of keys (Schlüsselverlust)",
    "environmental": "Environmental damage (Umweltschäden)",
    "product": "Product liability (Produkthaftpflicht)",
    "fire": "Fire (Feuer)",
    "water": "Tap water (Leitungswasser)",
    "burglary": "Burglary (Einbruchdiebstahl)",
    "storm": "Storm and hail (Sturm, Hagel)",
    "natural_hazards": "Natural hazards (Elementarschäden)",
    "glass_breakage": "Glass breakage (Glasbruch)",
    "interruption": "Business interruption (Betriebsunterbrechung)",
    GENERAL: "All insured risks (no risk named)",
    OTHER_RISK: "Other",
}

# What happened to a stated value from one version to the next.
CHANGED = "changed"
ADDED = "added"
NOT_STATED = "not_stated"
NOW_EXCLUDED = "now_excluded"
NOW_INSURED = "now_insured"
CHANGE_LABELS = {
    CHANGED: "Changed",
    ADDED: "New",
    NOT_STATED: "No longer stated",
    NOW_EXCLUDED: "Now excluded",
    NOW_INSURED: "Now insured",
}


def covers_match(required: str, held: str) -> bool:
    """Whether a policy for `held` is the kind of insurance `required` asks for."""
    if required in (UNSPECIFIED, held):
        return True
    for family in (_LIABILITY_COVERS, _PROPERTY_COVERS):
        if required in family and held in family:
            # "A liability insurance" is met by any; a named kind only by itself.
            return ANY_LIABILITY in (required, held) or ANY_PROPERTY in (required, held)
    return False


@dataclass(frozen=True)
class Fact:
    """One thing a document states, with where it stands."""

    kind: str
    # What it is within its kind: a party's role, a cost, a risk, a kind of insurance.
    name: str
    # A name, an ISO date, a decimal amount, or the words of the document.
    value: str
    page: int | None = None
    quote: str = ""
    # Of a cost: how often it is paid, a key of PERIOD_LABELS.
    period: str = ""
    # Of a requirement: the risks it names.
    risks: tuple[str, ...] = ()
    # Of a requirement: the role of the party it obliges, a key of PARTY_LABELS.
    party: str = ""


@dataclass(frozen=True)
class ContractRecord:
    """What was read from one document."""

    document_id: str
    filename: str
    category: str
    added_at: str
    document_kind: str
    facts: tuple[Fact, ...]
    needs_review: bool = False

    def of(self, kind: str, name: str = "") -> list[Fact]:
        return [fact for fact in self.facts if fact.kind == kind and name in ("", fact.name)]

    def first(self, kind: str, name: str = "") -> Fact | None:
        return next(iter(self.of(kind, name)), None)

    def day(self, name: str) -> date | None:
        fact = self.first(DATE, name)
        return date.fromisoformat(fact.value) if fact else None

    @property
    def number(self) -> Fact | None:
        """The policy or contract number the document names."""
        for label in ("Policy number", "Contract number"):
            if fact := self.first(REFERENCE, label):
                return fact
        return None

    @property
    def applies_from(self) -> date | None:
        return self.day("effective") or self.day("start") or self.day("document_date")


@dataclass(frozen=True)
class Stated:
    """A fact with the document that states it."""

    fact: Fact
    source: ContractRecord


@dataclass(frozen=True)
class Change:
    what: str
    version: ContractRecord
    old: Stated | None = None
    new: Stated | None = None


@dataclass(frozen=True)
class Contract:
    """One contract: its documents, oldest version first."""

    key: str
    contract_type: str
    versions: tuple[ContractRecord, ...]
    # What is stated as of the last version, and what changed on the way.
    stated: tuple[Stated, ...] = ()
    changes: tuple[Change, ...] = field(default=())

    @property
    def is_insurance(self) -> bool:
        return self.contract_type in INSURANCE_TYPES

    def of(self, kind: str, name: str = "") -> list[Stated]:
        return [held for held in self.stated if held.fact.kind == kind and name in ("", held.fact.name)]

    def first(self, kind: str, name: str = "") -> Stated | None:
        return next(iter(self.of(kind, name)), None)

    @property
    def number(self) -> Stated | None:
        for version in self.versions:
            if fact := version.number:
                return Stated(fact, version)
        return None

    @property
    def only_notices(self) -> bool:
        return all(version.document_kind == CHANGE_NOTICE for version in self.versions)

    @property
    def covers(self) -> list[str]:
        """The kinds of insurance a policy is; from its category when no line names one."""
        named = list(dict.fromkeys(held.fact.name for held in self.of(COVER)))
        if named or not self.is_insurance:
            return named
        return [ANY_LIABILITY if self.contract_type == LIABILITY else ANY_PROPERTY]

    def about(self, risk: str) -> Stated | None:
        """The last thing the documents say about a risk: a limit, that it is insured, or an exclusion."""
        return next((held for held in self.stated if held.fact.name == risk and held.fact.kind in _ABOUT_A_RISK), None)

    @property
    def other_party(self) -> str:
        """Who the contract is with, for its title."""
        for role in ("insurer", "landlord", "provider", "client", "contractor", "sender"):
            if held := self.first(PARTY, role):
                return held.fact.value
        return ""


_ABOUT_A_RISK = (LIMIT, INCLUDED, EXCLUSION)
# Kinds of which a later version's value replaces the earlier one.
_SINGLE = (PARTY, REFERENCE, DATE, TERM, COST, DEDUCTIBLE, COVER)
# Dates that belong to one document, not to the contract.
_OF_ONE_DOCUMENT = ("effective", "document_date")
_COMPARED = (TERM, COST, DEDUCTIBLE, LIMIT, INCLUDED, EXCLUSION)
_NAMED_ONCE = (PARTY, REFERENCE, COVER)


def _slot(fact: Fact) -> tuple[str, str]:
    """What a fact is about: a later fact for the same slot replaces it."""
    if fact.kind in _ABOUT_A_RISK and fact.name != OTHER_RISK:
        return ("risk", fact.name)
    if fact.kind in (EXCLUSION, REQUIREMENT):
        # Exclusions without a known risk, and requirements, stand side by side.
        return (fact.kind, f"{fact.name}|{fact.quote}")
    return (fact.kind, fact.name)


def _difference(old: Stated, new: Stated) -> str | None:
    before, after = old.fact, new.fact
    if before.kind != EXCLUSION and after.kind == EXCLUSION:
        return NOW_EXCLUDED
    if before.kind == EXCLUSION and after.kind != EXCLUSION:
        return NOW_INSURED
    if before.kind == after.kind == EXCLUSION:
        return None
    if after.value and (before.value, before.period) != (after.value, after.period):
        return CHANGED
    return None


def replay(versions: tuple[ContractRecord, ...]) -> tuple[tuple[Stated, ...], tuple[Change, ...]]:
    """What the versions state in the end, and what each changed.

    A change notice states only what changes: everything else stands as
    before. A new policy or contract replaces the one before it: what it
    no longer states is listed as such, not as removed, because the app
    cannot know why a line is gone.
    """
    state: dict[tuple[str, str], Stated] = {}
    changes: list[Change] = []
    for position, version in enumerate(versions):
        fresh: dict[tuple[str, str], Stated] = {}
        for fact in version.facts:
            if position and fact.kind == DATE and fact.name in _OF_ONE_DOCUMENT:
                continue
            # The first line that states something is the one kept for a document.
            fresh.setdefault(_slot(fact), Stated(fact, version))
        if position and version.document_kind == CHANGE_NOTICE:
            # Who the contract is with and what it is stay as the contract itself names them.
            fresh = {slot: new for slot, new in fresh.items() if new.fact.kind not in _NAMED_ONCE or slot not in state}
        if position:
            for slot, new in fresh.items():
                old = state.get(slot)
                if new.fact.kind not in _COMPARED:
                    continue
                if old is None:
                    what = NOW_EXCLUDED if new.fact.kind == EXCLUSION else ADDED
                    changes.append(Change(what, version, None, new))
                elif difference := _difference(old, new):
                    changes.append(Change(difference, version, old, new))
            if version.document_kind == ORIGINAL:
                changes.extend(
                    Change(NOT_STATED, version, old, None)
                    for slot, old in state.items()
                    if slot not in fresh and old.fact.kind in _COMPARED
                )
                state = {}
        state.update(fresh)
    return tuple(state.values()), tuple(changes)


def _order(record: ContractRecord) -> tuple[date, str, str]:
    day = record.applies_from
    if day is None:
        # A policy without a date stands before its notices; a notice without one, where it was added.
        day = date.min if record.document_kind == ORIGINAL else date.fromisoformat(record.added_at[:10])
    return day, record.added_at, record.filename


def group_contracts(records: list[ContractRecord]) -> list[Contract]:
    """The records as contracts: one for each policy or contract number, else one for each document."""
    groups: dict[tuple[str, str], list[ContractRecord]] = {}
    for record in records:
        contract_type = TYPE_OF_CATEGORY[record.category]
        number = record.number
        key = reference_key(number.value) if number else None
        groups.setdefault((contract_type, key or f"document:{record.document_id}"), []).append(record)
    contracts = []
    for (contract_type, key), members in groups.items():
        versions = tuple(sorted(members, key=_order))
        stated, changes = replay(versions)
        contracts.append(Contract(key, contract_type, versions, stated, changes))
    order = list(CONTRACT_TYPE_LABELS)
    return sorted(contracts, key=lambda contract: (order.index(contract.contract_type), contract.key))


def _facts_from_json(text: str) -> tuple[Fact, ...]:
    return tuple(Fact(**{**saved, "risks": tuple(saved.get("risks", ()))}) for saved in json.loads(text))


def save_record(
    document_id: str,
    document_kind: str,
    facts: list[Fact],
    database_path: Path = DATABASE_PATH,
) -> None:
    """Keep what was read from a document; what was read from it before is replaced."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO contract_records (
                document_id, document_kind, facts_json, reader_version, read_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                document_id,
                document_kind,
                json.dumps([asdict(fact) for fact in facts], ensure_ascii=False),
                READER_VERSION,
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )


def read_versions(database_path: Path = DATABASE_PATH) -> dict[str, int]:
    """The documents that have a record, each with the version of the rules that read it."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute("SELECT document_id, reader_version FROM contract_records").fetchall()
    return {row["document_id"]: row["reader_version"] for row in rows}


def list_records(database_path: Path = DATABASE_PATH) -> list[ContractRecord]:
    """The records of the documents that are in a contract category now."""
    initialize_database(database_path)
    marks = ", ".join("?" for _ in CONTRACT_CATEGORIES)
    with closing(_connect(database_path)) as connection, connection:
        # A deleted document takes its record along.
        connection.execute(
            "DELETE FROM contract_records WHERE document_id NOT IN (SELECT document_id FROM business_documents)"
        )
        rows = connection.execute(
            f"""
            SELECT records.document_id, documents.filename, business.category, business.added_at,
                   business.review_status, records.document_kind, records.facts_json
            FROM contract_records AS records
            JOIN business_documents AS business ON business.document_id = records.document_id
            JOIN documents ON documents.document_id = records.document_id
            WHERE business.category IN ({marks})
            ORDER BY business.added_at, documents.filename
            """,
            CONTRACT_CATEGORIES,
        ).fetchall()
    return [
        ContractRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            category=row["category"],
            added_at=row["added_at"],
            document_kind=row["document_kind"],
            facts=_facts_from_json(row["facts_json"]),
            needs_review=row["review_status"] == NEEDS_REVIEW,
        )
        for row in rows
    ]


def list_contracts(database_path: Path = DATABASE_PATH) -> list[Contract]:
    return group_contracts(list_records(database_path))


def own_parts(name: str) -> list[str]:
    """The names in "Jonas Beispiel, Beispiel Fahrradwerkstatt": each can be the business."""
    return [part.strip() for part in re.split(r",|\bc/o\b|\binh\.", name, flags=re.IGNORECASE) if part.strip()]
