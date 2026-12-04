"""The cash transactions of Muster Kreativstudio from January 2024 to November 2026: synthetic, made by rules.

Every amount follows a fixed rule below, so the same code makes the same
transactions every time, and the answer keys (business_dataset_cash_truth.py)
can be worked out from them without the app. Nothing here is real; the
counterparties are the made-up parties of the documents (business_dataset.py)
and a few more made-up ones.

What the transactions hold:

- Service income (henna appointments) in three to six payments a month, by
  season: low in winter, highest in July; 10 % more in 2025 and 15 % more in
  2026 than in 2024. Henna sets sold at Christmas markets in November and
  December.
- Materials at 12 % of the month's service income in 2024, 14 % in 2025, and
  17 % in 2026, plus a stock purchase every April; marketing that rises every
  year: the realistic rise in costs.
- A recurring software subscription: an appointment app until March 2026,
  then the subscription of the document SYNTHETISCH_12 (19,00 EUR plus VAT,
  22,61 EUR a month: a small business pays the VAT and cannot reclaim it).
- The liability premium each March, the workspace rent from the move on,
  the tax adviser each May, office supplies each quarter.
- One-off expenses that make months negative: a starter kit (January 2024),
  airbrush equipment (January 2025), the move (August 2026).
- Owner contributions and private withdrawals, and transfers from the cash
  box to the bank: in no operating figure.
- The customer invoice 2026-007 (SYNTHETISCH_05) paid in full, and 150,00 EUR
  of the customer invoice 2026-011 (SYNTHETISCH_06): partly paid. The
  supplier invoices NF-2026-0418 and AB-2026-1107 stay unpaid.
- Three transactions of November 2026 are entered by hand (MANUAL). The bank
  file of November holds one of them again, two days later: the duplicate
  candidate, which the import is to flag and leave out.
- Missing information: the deposit the lease asks for has no transaction,
  and one cash purchase has no receipt.

The transactions are given to the app as two CSV files, the way a bank or
spreadsheet exports them (German dates and amounts), and three entries by
hand.
"""

from dataclasses import dataclass, replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from document_assistant import business_dataset as ds
from document_assistant.cash_flow import (
    INTERNAL_TRANSFER,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
    SIGNS,
)

CENT = Decimal("0.01")
FIRST_DAY = date(2024, 1, 1)
LAST_DAY = date(2026, 11, 30)
YEARS = (2024, 2025, 2026)

# What the months of 2024 bring in from appointments; the later years grow from it.
DEMAND_2024 = (520, 560, 780, 1040, 1480, 1980, 2240, 2120, 1460, 880, 700, 980)
GROWTH = {2024: Decimal("1.00"), 2025: Decimal("1.10"), 2026: Decimal("1.15")}
_WEIGHTS = (Decimal(24), Decimal(20), Decimal(18), Decimal(15), Decimal(13), Decimal(10))
_SERVICE_DAYS = (4, 9, 13, 17, 21, 25)
_CUSTOMERS = ("Privatkundschaft", "Laufkundschaft", "Veranstaltungskundschaft")
CHRISTMAS_SETS = {
    (2024, 11): "180.00",
    (2024, 12): "420.00",
    (2025, 11): "210.00",
    (2025, 12): "480.00",
    (2026, 11): "240.00",
}

MATERIALS_RATE = {2024: Decimal("0.12"), 2025: Decimal("0.14"), 2026: Decimal("0.17")}
STOCK_UP = {2024: "180.00", 2025: "210.00", 2026: "260.00"}
MARKETING = {2024: "35.00", 2025: "55.00", 2026: "80.00"}
# One more for print or ads: (year, month) -> amount.
MARKETING_EXTRA = {(2025, 4): "180.00", (2026, 4): "260.00", (2026, 5): "120.00", (2026, 6): "120.00"}
OLD_APP = "Termin Beispiel App"
OLD_APP_FEE = "9.90"
SOFTWARE_GROSS = (ds.SOFTWARE_NET * (1 + ds.VAT_RATE)).quantize(CENT)
TRAVEL = {2024: "42.00", 2025: "48.00", 2026: "55.00"}
TAX_ADVISER = {2025: "380.00", 2026: "420.00"}
OFFICE = "24.90"
ONE_OFF = (
    (date(2024, 1, 10), "450.00", "Atelierbedarf Muster GmbH", "Startausstattung Atelier"),
    (date(2025, 1, 14), "1180.00", "Atelierbedarf Muster GmbH", "Airbrush-Ausrüstung"),
    (date(2026, 8, 24), "640.00", "Transporte Beispiel", "Umzug ins Atelier"),
)
CONTRIBUTIONS = ((date(2024, 1, 3), "1000.00", "Startkapital"), (date(2026, 8, 20), "1500.00", "Einlage für den Umzug"))
WITHDRAWAL = {2024: "500.00", 2025: "650.00", 2026: "750.00"}
LOW_WITHDRAWAL = "300.00"
TRANSFER = "250.00"
# The invoice payments: (dataset document, day, amount).
EVENT_PAID = (date(2026, 6, 26), ds.EVENT_INVOICE.total)
WEDDING_PART = (date(2026, 9, 30), Decimal("150.00"))
CASH_WITHOUT_RECEIPT = Decimal("37.80")

# How the CSV files write a type and a category.
TYPE_NAMES = {
    OPERATING_INCOME: "Einnahme",
    OPERATING_EXPENSE: "Ausgabe",
    OWNER_CONTRIBUTION: "Privateinlage",
    PRIVATE_WITHDRAWAL: "Privatentnahme",
    INTERNAL_TRANSFER: "Umbuchung",
}
CATEGORY_NAMES = {
    "services": "Dienstleistung",
    "goods_sold": "Warenverkauf",
    "materials": "Material",
    "marketing": "Werbung",
    "software": "Software",
    "insurance": "Versicherung",
    "rent": "Miete",
    "travel": "Fahrtkosten",
    "professional_services": "Beratung",
    "office": "Bürobedarf",
    "other_expense": "Sonstige Ausgaben",
}
HEADER = ("Buchungstag", "Betrag", "Art", "Kategorie", "Gegenpartei", "Verwendungszweck")
HISTORY_FILE = "SYNTHETISCH_umsaetze-2024-01-bis-2026-10.csv"
NOVEMBER_FILE = "SYNTHETISCH_umsaetze-2026-11.csv"
# The first line of each file; it holds the separator, so the import finds it, and the header is line 2.
FILE_MARK = "Hinweis;SYNTHETISCH - Testdaten - keine echten Umsätze"
HEADER_LINE = 2


@dataclass(frozen=True)
class Entry:
    day: date
    kind: str
    amount: Decimal
    category: str
    counterparty: str
    description: str
    # The dataset document of the invoice this pays, or "".
    invoice: str = ""
    # Entered by hand in the app, not in a CSV file.
    manual: bool = False
    entry_id: str = ""

    @property
    def signed(self) -> Decimal:
        return self.amount * SIGNS[self.kind]


def _round5(amount: Decimal) -> Decimal:
    return (amount / 5).quantize(Decimal(1), ROUND_HALF_UP) * 5


def _money(value: str | Decimal) -> Decimal:
    return Decimal(value).quantize(CENT)


def _months() -> list[tuple[int, int]]:
    return [(year, month) for year in YEARS for month in range(1, 13) if date(year, month, 1) <= LAST_DAY]


def service_payments(year: int, month: int) -> list[Decimal]:
    """The appointment payments of a month: three to six parts of the month's demand, in steps of 5 EUR."""
    demand = _round5(DEMAND_2024[month - 1] * GROWTH[year])
    count = 3 if demand < 800 else 4 if demand < 1300 else 5 if demand < 2000 else 6
    weights = _WEIGHTS[:count]
    parts = [_round5(demand * weight / sum(weights)) for weight in weights[:-1]]
    return [_money(part) for part in (*parts, demand - sum(parts))]


def _month(year: int, month: int) -> list[Entry]:
    tag = f"{month:02d}/{year}"
    found: list[Entry] = []

    def add(day: int, kind: str, amount: str | Decimal, category: str, who: str, what: str, **more) -> None:
        found.append(Entry(date(year, month, day), kind, _money(amount), category, who, what, **more))

    services = service_payments(year, month)
    for number, amount in enumerate(services):
        add(
            _SERVICE_DAYS[number],
            OPERATING_INCOME,
            amount,
            "services",
            _CUSTOMERS[number % 3],
            f"Henna-Termine {tag} ({number + 1})",
        )
    if (year, month) in CHRISTMAS_SETS:
        add(
            6,
            OPERATING_INCOME,
            CHRISTMAS_SETS[(year, month)],
            "goods_sold",
            "Weihnachtsmarkt Musterstadt",
            f"Henna-Sets Weihnachtsmarkt {tag}",
        )
    materials = (sum(services, Decimal(0)) * MATERIALS_RATE[year]).quantize(CENT, ROUND_HALF_UP)
    paste = (materials * Decimal("0.6")).quantize(CENT, ROUND_HALF_UP)
    add(8, OPERATING_EXPENSE, paste, "materials", ds.PAINTS.name, f"Henna-Paste und Öle {tag}")
    add(18, OPERATING_EXPENSE, materials - paste, "materials", ds.SUPPLIES.name, f"Schablonen und Zubehör {tag}")
    if month == 4:
        add(2, OPERATING_EXPENSE, STOCK_UP[year], "materials", ds.PAINTS.name, f"Saisonvorrat Henna {year}")
    add(5, OPERATING_EXPENSE, MARKETING[year], "marketing", "Social Media Beispiel", f"Anzeigen {tag}")
    if (year, month) in MARKETING_EXTRA:
        add(
            7,
            OPERATING_EXPENSE,
            MARKETING_EXTRA[(year, month)],
            "marketing",
            "Druckerei Beispiel",
            f"Flyer und Plakate {tag}",
        )
    if date(year, month, 1) < ds.SOFTWARE_BEGINS:
        add(15, OPERATING_EXPENSE, OLD_APP_FEE, "software", OLD_APP, f"Online-Terminbuchung {tag}")
    else:
        add(
            1,
            OPERATING_EXPENSE,
            SOFTWARE_GROSS,
            "software",
            ds.SOFTWARE.name,
            f"Abo {ds.SOFTWARE_NUMBER} {tag}",
            manual=(year, month) == (2026, 11),
        )
    if month == ds.POLICY_BEGINS.month and date(year, month, 1) >= ds.POLICY_BEGINS:
        add(1, OPERATING_EXPENSE, ds.PREMIUM, "insurance", ds.INSURER.name, f"Jahresbeitrag {ds.POLICY_NUMBER} {year}")
    if date(year, month, 1) >= ds.MOVED_ON:
        add(
            3,
            OPERATING_EXPENSE,
            ds.RENT + ds.SERVICE_CHARGE,
            "rent",
            ds.LANDLORD.name,
            f"Miete {ds.LEASE_NUMBER} {tag}",
        )
    if month in (6, 7, 8):
        add(20, OPERATING_EXPENSE, TRAVEL[year], "travel", "Tankstelle Beispiel", f"Fahrten zu Sommerfesten {tag}")
    if month == 5 and year in TAX_ADVISER:
        add(
            12,
            OPERATING_EXPENSE,
            TAX_ADVISER[year],
            "professional_services",
            "Steuerberatung Beispiel",
            f"Steuererklärung {year - 1}",
        )
    if month in (1, 4, 7, 10):
        add(11, OPERATING_EXPENSE, OFFICE, "office", "Bürobedarf Beispiel", f"Büromaterial {tag}")
    for when, cost, who, what in ONE_OFF:
        if (when.year, when.month) == (year, month):
            add(when.day, OPERATING_EXPENSE, cost, "other_expense", who, what)
    for when, paid_in, what in CONTRIBUTIONS:
        if (when.year, when.month) == (year, month):
            add(when.day, OWNER_CONTRIBUTION, paid_in, "", ds.OWNER, what)
    low = month in (1, 2, 11, 12)
    add(
        28,
        PRIVATE_WITHDRAWAL,
        LOW_WITHDRAWAL if low else WITHDRAWAL[year],
        "",
        ds.OWNER,
        f"Privatentnahme {tag}",
        manual=(year, month) == (2026, 11),
    )
    if year >= 2025 and month in (3, 6, 9, 12):
        last = 31 if month in (3, 12) else 30
        add(last, INTERNAL_TRANSFER, TRANSFER, "", "Eigenes Konto", f"Bareinzahlung Kasse auf Bank {tag}")
    if (year, month) == (EVENT_PAID[0].year, EVENT_PAID[0].month):
        add(
            EVENT_PAID[0].day,
            OPERATING_INCOME,
            EVENT_PAID[1],
            "services",
            ds.AGENCY.name,
            f"Rechnung {ds.EVENT_INVOICE.number}",
            invoice="D05",
        )
    if (year, month) == (WEDDING_PART[0].year, WEDDING_PART[0].month):
        add(
            WEDDING_PART[0].day,
            OPERATING_INCOME,
            WEDDING_PART[1],
            "services",
            ds.WEDDINGS.name,
            f"Teilzahlung Rechnung {ds.WEDDING_INVOICE.number}",
            invoice="D06",
        )
    if (year, month) == (2026, 11):
        add(
            14,
            OPERATING_EXPENSE,
            CASH_WITHOUT_RECEIPT,
            "materials",
            "Drogerie Beispiel",
            "Barkauf Hennaöl, Beleg fehlt",
            manual=True,
        )
    return found  # fmt: skip


def _entries() -> tuple[Entry, ...]:
    found = [entry for year, month in _months() for entry in _month(year, month)]
    found.sort(key=lambda entry: (entry.day, entry.kind, entry.description))
    return tuple(replace(entry, entry_id=f"T{number:04d}") for number, entry in enumerate(found, start=1))


ENTRIES = _entries()
BY_ENTRY = {entry.entry_id: entry for entry in ENTRIES}
MANUAL = tuple(entry for entry in ENTRIES if entry.manual)
# The software payment of November again, as the bank books it two days after it was entered by hand.
_TWICE = next(entry for entry in MANUAL if entry.category == "software")
DUPLICATE_ROW = replace(_TWICE, day=date(2026, 11, 3), description=f"{_TWICE.description} Lastschrift", manual=False,
                        entry_id="DUP1")  # fmt: skip
DUPLICATE_OF = _TWICE.entry_id


def german_amount(entry: Entry) -> str:
    whole, cents = f"{entry.amount:,.2f}".split(".")
    text = f"{whole.replace(',', '.')},{cents}"
    return f"-{text}" if SIGNS[entry.kind] < 0 else text


def csv_bytes(entries: tuple[Entry, ...] | list[Entry]) -> bytes:
    """A semicolon CSV file as a German spreadsheet writes it, UTF-8 with BOM, with a line saying it is synthetic."""
    lines = [FILE_MARK, ";".join(HEADER)]
    for entry in entries:
        cells = (
            f"{entry.day:%d.%m.%Y}",
            german_amount(entry),
            TYPE_NAMES[entry.kind],
            CATEGORY_NAMES.get(entry.category, ""),
            entry.counterparty,
            entry.description,
        )
        lines.append(";".join(cells))
    return ("﻿" + "\r\n".join(lines) + "\r\n").encode("utf-8")


def history_rows() -> list[Entry]:
    """The rows of the first file: everything not entered by hand, up to October 2026."""
    return [entry for entry in ENTRIES if not entry.manual and entry.day < date(2026, 11, 1)]


def november_rows() -> list[Entry]:
    """The rows of the second file: November 2026 without the entries made by hand, and the duplicate."""
    rows = [entry for entry in ENTRIES if not entry.manual and entry.day >= date(2026, 11, 1)]
    return sorted([*rows, DUPLICATE_ROW], key=lambda entry: (entry.day, entry.description))


def manual_entries(entry: Entry) -> dict[str, object]:
    """An entry of the dataset as a person types it into the form of the Cash flow page."""
    return {
        "transaction_date": entry.day.isoformat(),
        "transaction_type": entry.kind,
        "amount": str(entry.amount),
        "currency": "EUR",
        "category": entry.category,
        "description": entry.description,
        "counterparty": entry.counterparty,
        "payment_method": "cash" if "Barkauf" in entry.description else "bank_transfer",
    }


def files() -> dict[str, bytes]:
    """The two CSV files to import, by file name."""
    return {HISTORY_FILE: csv_bytes(history_rows()), NOVEMBER_FILE: csv_bytes(november_rows())}
