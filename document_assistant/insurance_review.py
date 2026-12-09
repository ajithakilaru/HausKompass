"""An overview of the user's insurance, built from their saved letters.

The review lists the policies found in saved insurance letters, flags
common kinds of cover with no letter, possible double cover, and
cancellation deadlines coming up, and adds a checklist for comparing
offers and a list of comparison platforms.

It never recommends insurers or products: in Germany that is regulated
advice (§ 34d GewO), and the app has no data on real offers.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from document_assistant.document_extraction import DocumentExtraction, load_extraction
from document_assistant.document_store import (
    DATABASE_PATH,
    list_documents,
    list_saved_extractions,
)

# Cancellation deadlines this many days ahead are flagged.
CANCELLATION_WINDOW_DAYS = 90
INSURANCE_REVIEW_NOTICE = (
    "General information, not insurance advice. HausKompass does not "
    "recommend insurers or products. The review only sees saved letters, so "
    "a missing letter does not mean that a policy is missing."
)


# Keys of review_insurance() whose values are fixed reference content and
# never contain personal data.
REVIEW_REFERENCE_KEYS = (
    "notice",
    "no_letter_found",
    "comparison_checklist",
    "comparison_platforms",
)


# How much a kind of cover matters, shown translated in the chat.
PRIORITIES = ("mandatory", "recommended", "depends on your situation")


@dataclass(frozen=True)
class CoverType:
    key: str
    name: str
    # One of PRIORITIES.
    priority: str
    who_needs_it: str
    # Patterns that identify this cover in an extracted insurance type.
    keywords: tuple[str, ...]


# Ordered so that a more specific cover matches before a general one:
# "Kfz-Haftpflicht" is car insurance, not personal liability.
COVER_TYPES: list[CoverType] = [
    CoverType(
        "car",
        "Car insurance (Kfz-Versicherung)",
        "mandatory",
        "Required for every registered vehicle (liability part).",
        ("kfz", r"\bcar\b", r"\bmotor", r"\bauto", "vehicle", "kasko"),
    ),
    CoverType(
        "health",
        "Health insurance (Krankenversicherung)",
        "mandatory",
        "Required for everyone living in Germany.",
        ("kranken", "health", "pflege", r"long-term care"),
    ),
    CoverType(
        "dental",
        "Supplementary dental insurance (Zahnzusatzversicherung)",
        "depends on your situation",
        "Optional extra on top of health insurance.",
        ("zahn", "dental"),
    ),
    CoverType(
        "legal_expenses",
        "Legal expenses insurance (Rechtsschutzversicherung)",
        "depends on your situation",
        "Useful if you want lawyer and court costs covered.",
        ("rechtsschutz", "legal"),
    ),
    CoverType(
        "personal_liability",
        "Personal liability insurance (Privathaftpflicht)",
        "recommended",
        "Recommended for every household.",
        ("haftpflicht", "liability"),
    ),
    CoverType(
        "occupational_disability",
        "Occupational disability insurance (Berufsunfähigkeitsversicherung)",
        "recommended",
        "Recommended for anyone who depends on their income from work.",
        ("berufsunfähig", "berufsunfaehig", "occupational", "disability"),
    ),
    CoverType(
        "household_contents",
        "Household contents insurance (Hausratversicherung)",
        "depends on your situation",
        "Useful when replacing your belongings would be hard to afford.",
        ("hausrat", "contents"),
    ),
    CoverType(
        "building",
        "Building insurance (Wohngebäudeversicherung)",
        "depends on your situation",
        "For owners of a house or flat; banks usually require it.",
        ("wohngebäude", "wohngebaeude", "building"),
    ),
    CoverType(
        "life",
        "Term life insurance (Risikolebensversicherung)",
        "depends on your situation",
        "For people whose partner, children, or loan depend on their income.",
        ("leben", r"\blife\b"),
    ),
]
_COVER_BY_KEY = {cover.key: cover for cover in COVER_TYPES}

COMPARISON_CHECKLIST = [
    "Same coverage amount (Versicherungssumme) in every offer you compare",
    "Deductible (Selbstbeteiligung) per claim",
    "Exclusions and waiting periods in the contract terms",
    "Contract term and notice period",
    "How and when the premium can rise",
    "Waiver of the underinsurance deduction or of cuts for gross negligence",
    "The product information sheet (Produktinformationsblatt) of each offer",
    "Do not cancel your current policy before the new one is confirmed",
]


@dataclass(frozen=True)
class ComparisonPlatform:
    name: str
    url: str
    kind: str
    note: str


COMPARISON_PLATFORMS = [
    ComparisonPlatform(
        "Check24",
        "https://www.check24.de/versicherungen/",
        "Comparison portal",
        "Licensed broker paid by commission; not every insurer is listed.",
    ),
    ComparisonPlatform(
        "Verivox",
        "https://www.verivox.de/versicherungen/",
        "Comparison portal",
        "Licensed broker paid by commission; not every insurer is listed.",
    ),
    ComparisonPlatform(
        "Stiftung Warentest (Finanztest)",
        "https://www.test.de/thema/versicherungen/",
        "Independent tests",
        "Tests and ratings of policies, without commission.",
    ),
    ComparisonPlatform(
        "Verbraucherzentrale",
        "https://www.verbraucherzentrale.de/wissen/geld-versicherungen",
        "Independent advice",
        "Consumer advice centres; personal advice for a small fee.",
    ),
    ComparisonPlatform(
        "Bund der Versicherten",
        "https://www.bundderversicherten.de/",
        "Consumer association",
        "Policyholders' association with guides on which cover you need.",
    ),
]


def cover_type_of(insurance_type: str | None) -> CoverType | None:
    """The kind of cover an extracted insurance type names, if known."""
    if not insurance_type:
        return None
    text = insurance_type.casefold()
    for cover in COVER_TYPES:
        if any(re.search(keyword, text) for keyword in cover.keywords):
            return cover
    return None


def reference_key(reference_number: str | None) -> str | None:
    if not reference_number:
        return None
    return re.sub(r"[\s\-/.]", "", reference_number).casefold() or None


def _policy_from(
    filename: str, saved_on: str, document_extraction: DocumentExtraction, today: date
) -> dict:
    # The insurance schema is built at run time (build_extraction_model).
    extraction: Any = document_extraction
    cover = cover_type_of(extraction.insurance_type)
    premium = extraction.premium
    deadlines = []
    for due in extraction.due_dates:
        try:
            due_date = date.fromisoformat(due.date)
        except ValueError:
            continue
        if due_date >= today:
            deadlines.append(
                {
                    "date": due_date.isoformat(),
                    "description": due.description,
                    "days_from_today": (due_date - today).days,
                }
            )
    return {
        "document": filename,
        "saved_on": saved_on,
        "insurance_type": extraction.insurance_type or "Unknown insurance",
        "cover": cover.key if cover else "other",
        "premium": premium.amount if premium else None,
        "billing_period": premium.billing_period if premium else None,
        "coverage_amount": extraction.coverage_amount,
        "deductible": extraction.deductible,
        "upcoming_deadlines": sorted(deadlines, key=lambda item: item["date"]),
        "_reference": reference_key(extraction.reference_number),
    }


def _insurance_letters(
    current: tuple[str, str, DocumentExtraction] | None,
    database_path: Path,
) -> list[tuple[str, str, str, DocumentExtraction]]:
    """(document_id, filename, saved_on, extraction) of insurance letters."""
    saved_on = {
        document.document_id: document.saved_at[:10]
        for document in list_documents(database_path)
    }
    letters = []
    for document_id, filename, extraction_json in list_saved_extractions(
        database_path
    ):
        extraction = load_extraction(extraction_json)
        if extraction.document_type == "insurance":
            letters.append(
                (document_id, filename, saved_on.get(document_id, ""), extraction)
            )
    if current is not None:
        document_id, filename, extraction = current
        if extraction.document_type == "insurance" and all(
            document_id != letter[0] for letter in letters
        ):
            letters.append((document_id, filename, "not saved", extraction))
    return letters


def review_insurance(
    today: date,
    current: tuple[str, str, DocumentExtraction] | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict:
    """Policies from saved insurance letters, gaps, and comparison help.

    current is (document_id, filename, extraction) of an uploaded document
    that may not be saved yet. Values are not masked.
    """
    policies = [
        _policy_from(filename, saved_on, extraction, today)
        for _, filename, saved_on, extraction in _insurance_letters(
            current, database_path
        )
    ]
    policies.sort(key=lambda policy: (policy["cover"], policy["saved_on"]))

    found = {policy["cover"] for policy in policies}
    no_letter_found = [
        {
            "cover": cover.name,
            "priority": cover.priority,
            "who_needs_it": cover.who_needs_it,
        }
        for cover in COVER_TYPES
        if cover.priority in ("mandatory", "recommended") and cover.key not in found
    ]

    # Letters of one policy share a reference number; different numbers
    # for the same cover may mean two policies for the same risk.
    references: dict[str, set[str]] = {}
    for policy in policies:
        if policy["cover"] != "other" and policy["_reference"]:
            references.setdefault(policy["cover"], set()).add(policy["_reference"])
    possible_double_cover = [
        {
            "cover": _COVER_BY_KEY[cover].name,
            "policies": len(numbers),
            "documents": [
                policy["document"] for policy in policies if policy["cover"] == cover
            ],
        }
        for cover, numbers in references.items()
        if len(numbers) > 1
    ]

    cancellation_deadlines = sorted(
        (
            {"document": policy["document"], **deadline}
            for policy in policies
            for deadline in policy["upcoming_deadlines"]
            if deadline["days_from_today"] <= CANCELLATION_WINDOW_DAYS
            and re.search(r"cancel|notice|kündig", deadline["description"], re.IGNORECASE)
        ),
        key=lambda item: item["date"],
    )

    return {
        "notice": INSURANCE_REVIEW_NOTICE,
        "policies": [
            {key: value for key, value in policy.items() if not key.startswith("_")}
            | {
                "cover": _COVER_BY_KEY[policy["cover"]].name
                if policy["cover"] in _COVER_BY_KEY
                else "Other insurance"
            }
            for policy in policies
        ],
        "no_letter_found": no_letter_found,
        "possible_double_cover": possible_double_cover,
        "cancellation_deadlines_soon": cancellation_deadlines,
        "comparison_checklist": COMPARISON_CHECKLIST,
        "comparison_platforms": [
            {
                "name": platform.name,
                "url": platform.url,
                "kind": platform.kind,
                "note": platform.note,
            }
            for platform in COMPARISON_PLATFORMS
        ],
    }
