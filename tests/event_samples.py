"""Synthetic documents with deadlines, of the fictional bicycle workshop of business_samples.py.

One invoice (invoice_samples.py has it), one insurance renewal, and one
letter of the tax office, each in the variants the tests need. Nothing
here is real, and every document says SYNTHETISCH.
"""

from business_samples import US, letter

INSURER = ("Muster Versicherung AG", "Sicherheitsring 4 · 50667 Köln")
TAX_OFFICE = ("Finanzamt Beispielstadt", "Steuerweg 9 · 54321 Beispielstadt")


def insurance(expiry: str = "01.06.2027", notice: bool = True, price: bool = True) -> list[str]:
    """A policy that renews: when it ends, how to cancel, and a new premium."""
    body = [
        "Versicherungsschein zur Betriebshaftpflichtversicherung",
        "Versicherungsnummer: BH-778899",
        "Versicherungsnehmer: Jonas Beispiel",
        f"Vertragsablauf: {expiry}",
        "Der Vertrag verlängert sich stillschweigend um jeweils ein Jahr.",
    ]
    if notice:
        body.append("Kündigungsfrist: 3 Monate zum Ablauf")
    if price:
        body.append("Beitragsanpassung zum 01.06.2027: neuer Jahresbeitrag 410,00 EUR")
    return letter(*INSURER, US, body)


def tax_notice(dated: str | None = "02.11.2026") -> list[str]:
    """A notice with an amount to pay and the information on the objection."""
    body = [
        "Bescheid über die Festsetzung der Umsatzsteuer-Vorauszahlung",
        "Steuernummer: 000/000/00000",
        "Festsetzung für das 3. Quartal 2026",
        "Zu zahlen: 412,30 EUR",
        "Fällig am 10.12.2026",
        "Rechtsbehelfsbelehrung: Gegen diesen Bescheid ist der Einspruch gegeben.",
    ]
    if dated:
        body.insert(0, f"Datum: {dated}")
    return letter(*TAX_OFFICE, US, body)


# A letter that asks for something by a day; no notice, so no objection period.
TAX_REQUEST_LINES = letter(
    *TAX_OFFICE,
    US,
    [
        "Datum: 20.11.2026",
        "Steuernummer: 000/000/00000",
        "Umsatzsteuer-Voranmeldung Oktober 2026",
        "Bitte reichen Sie die fehlenden Belege bis zum 15.12.2026 ein.",
    ],
)
