"""Three years of a fictional business's cash flow (2024, 2025, 2026), for the year-over-year tests.

Every amount follows a fixed rule, so a test can work out what a month or
a year should add up to. Synthetic test data: no real business, person, or
account. Entries are made up to AS_OF only, as a person would have entered
them by then.

Each month has:

- income: services on the 5th (3.000 + 50 × month in 2024, 3.300 + 50 × month
  in 2025, 3.150 + 50 × month in 2026) and goods sold on the 12th
  (400 + 10 × month, 5 % more in 2026);
- expenses: rent on the 1st (850, 900, 950), materials on the 8th
  (600 + 20 × month, 15 % more in 2025, 40 % more in 2026), software on the
  15th (49, 59, 99), and marketing on the 22nd in 2026 only (250);
- not operating: an internal transfer of 500 to the cash box on the 20th
  and a private withdrawal of 1.000 on the 25th.

Once a year: insurance on 15 March (420, 450, 480). Once only: materials of
29,00 on 29 February 2024, and a repair of 5.000 (professional services) on
18 March 2025, which makes March 2025 a month with a negative net cash flow.
"""

from contextlib import closing
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from document_assistant.cash_flow import (
    INTERNAL_TRANSFER,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    PRIVATE_WITHDRAWAL,
    business_workspace_id,
    insert_transaction,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

AS_OF = date(2026, 12, 3)
YEARS = (2024, 2025, 2026)
CENT = Decimal("0.01")

RENT = {2024: Decimal(850), 2025: Decimal(900), 2026: Decimal(950)}
SOFTWARE = {2024: Decimal(49), 2025: Decimal(59), 2026: Decimal(99)}
INSURANCE = {2024: Decimal(420), 2025: Decimal(450), 2026: Decimal(480)}
SERVICES_BASE = {2024: Decimal(3000), 2025: Decimal(3300), 2026: Decimal(3150)}
MATERIALS_FACTOR = {2024: Decimal(1), 2025: Decimal("1.15"), 2026: Decimal("1.40")}
GOODS_FACTOR = {2024: Decimal(1), 2025: Decimal(1), 2026: Decimal("1.05")}


def _cents(amount: Decimal) -> Decimal:
    return amount.quantize(CENT, ROUND_HALF_UP)


def history(until: date = AS_OF) -> list[tuple[date, str, Decimal, str, str]]:
    """Every entry up to a day: (day, type, amount, category, counterparty), in order of the day."""
    rows: list[tuple[date, str, Decimal, str, str]] = []
    for year in YEARS:
        for month in range(1, 13):
            rows += [
                (date(year, month, 1), OPERATING_EXPENSE, RENT[year], "rent", "Immobilien Muster KG"),
                (
                    date(year, month, 5),
                    OPERATING_INCOME,
                    SERVICES_BASE[year] + 50 * month,
                    "services",
                    "Kundschaft Muster",
                ),
                (
                    date(year, month, 8),
                    OPERATING_EXPENSE,
                    _cents((600 + 20 * month) * MATERIALS_FACTOR[year]),
                    "materials",
                    "Radteile Muster GmbH",
                ),
                (
                    date(year, month, 12),
                    OPERATING_INCOME,
                    _cents((400 + 10 * month) * GOODS_FACTOR[year]),
                    "goods_sold",
                    "Laufkundschaft",
                ),
                (date(year, month, 15), OPERATING_EXPENSE, SOFTWARE[year], "software", "Software Muster AG"),
                (date(year, month, 20), INTERNAL_TRANSFER, Decimal(500), "", "Kasse"),
                (date(year, month, 25), PRIVATE_WITHDRAWAL, Decimal(1000), "", "Inhaberin"),
            ]
            if year == 2026:
                rows.append((date(year, month, 22), OPERATING_EXPENSE, Decimal(250), "marketing", "Werbung Muster"))
        rows.append((date(year, 3, 15), OPERATING_EXPENSE, INSURANCE[year], "insurance", "Versicherung Muster AG"))
    rows.append((date(2024, 2, 29), OPERATING_EXPENSE, Decimal("29.00"), "materials", "Radteile Muster GmbH"))
    rows.append((date(2025, 3, 18), OPERATING_EXPENSE, Decimal(5000), "professional_services", "Werkstatt Muster"))
    return sorted((row for row in rows if row[0] <= until), key=lambda row: (row[0], row[1], row[3]))


def load_history(until: date = AS_OF) -> int:
    """Enter the history into the open business workspace in one database transaction; return how many."""
    initialize_database(DATABASE_PATH)
    workspace_id = business_workspace_id()
    rows = history(until)
    with closing(_connect(DATABASE_PATH)) as connection, connection:
        for day, kind, amount, category, who in rows:
            insert_transaction(
                connection,
                workspace_id,
                {
                    "transaction_date": day.isoformat(),
                    "transaction_type": kind,
                    "amount": f"{amount:.2f}".replace(".", ","),
                    "category": category,
                    "counterparty": who,
                    "payment_method": "bank_transfer",
                    "description": "SYNTHETISCH – Testdaten",
                },
            )
    return len(rows)


def operating(kind: str, start: date, end: date) -> Decimal:
    """What the history adds up to for one operating type between two days, worked out from the rules."""
    return sum((amount for day, found, amount, _, _ in history() if found == kind and start <= day <= end), Decimal(0))
