"""Synthetic contracts and policies of the fictional bicycle workshop of business_samples.py.

One business liability policy, one change notice to it, and one
commercial lease that obliges the tenant to be insured, plus the
variants the tests need. Nothing here is real, and every document says
SYNTHETISCH.
"""

from business_samples import US, letter

INSURER = ("Muster Versicherung AG", "Sicherheitsring 4 · 50667 Köln")
OTHER_INSURER = ("Beispiel Assekuranz AG", "Hafenstraße 12 · 20095 Hamburg")
POLICY_NUMBER = "BHV-2026-4711"


def policy(
    number: str = POLICY_NUMBER,
    limit: str = "3.000.000,00 EUR",
    insurer: tuple[str, str] = INSURER,
    dated: bool = True,
) -> list[str]:
    """A business liability policy: limits for each kind of damage, a deductible, exclusions."""
    body = [
        "Versicherungsschein zur Betriebshaftpflichtversicherung",
        f"Versicherungsschein-Nr.: {number}",
        "Versicherungsnehmer: Beispiel Fahrradwerkstatt",
        "Der Vertrag verlängert sich um jeweils ein Jahr.",
        "Kündigungsfrist: 3 Monate zum Ablauf",
        "Jahresbeitrag: 480,00 EUR",
        "Deckungssummen je Versicherungsfall",
        f"Personen- und Sachschäden: {limit}",
        "Vermögensschäden: 100.000,00 EUR",
        "Mietsachschäden an gemieteten Räumen: 300.000,00 EUR",
        "Selbstbeteiligung je Schadenfall: 250,00 EUR",
        "Nicht versichert sind:",
        "- Schäden durch Asbest",
        "- Umweltschäden",
    ]
    if dated:
        body[3:3] = ["Versicherungsbeginn: 01.01.2026", "Vertragsablauf: 01.01.2027"]
        body.insert(0, "Datum: 15.12.2025")
    return letter(*insurer, US, body)


# The change notice: a higher premium and deductible, and one risk no longer insured.
NOTICE_LINES = letter(
    *INSURER,
    US,
    [
        "Datum: 10.06.2026",
        f"Nachtrag Nr. 1 zum Versicherungsschein Nr. {POLICY_NUMBER}",
        "Betriebshaftpflichtversicherung",
        "Die folgenden Änderungen gelten ab dem 01.07.2026.",
        "Jahresbeitrag neu: 540,00 EUR",
        "Selbstbeteiligung je Schadenfall: 500,00 EUR",
        "Mietsachschäden sind ab dem 01.07.2026 nicht mehr versichert.",
    ],
)


def lease(glass: bool = True) -> list[str]:
    """A commercial lease whose § 12 obliges the tenant to be insured."""
    lines = [
        "SYNTHETISCH - kein echtes Dokument",
        "Gewerbemietvertrag",
        "Vertragsnummer: GM-2026-03",
        "zwischen Immobilien Muster KG (Vermieter)",
        "und Jonas Beispiel, Beispiel Fahrradwerkstatt (Mieter)",
        "§ 1 Mietgegenstand: Ladenlokal mit Werkstatt, Musterweg 3",
        "§ 2 Mietbeginn: 01.02.2026",
        "§ 3 Die monatliche Miete beträgt 1.200,00 EUR.",
        "§ 4 Nebenkostenvorauszahlung monatlich: 250,00 EUR",
        "§ 5 Kaution: 3.600,00 EUR",
        "§ 6 Kündigungsfrist: 6 Monate zum Jahresende",
        "§ 12 Versicherungen",
        "Der Mieter ist verpflichtet, eine Betriebshaftpflichtversicherung mit einer Deckungssumme",
        "von mindestens 5.000.000,00 EUR für Personen- und Sachschäden abzuschließen.",
        "Die Versicherung muss Mietsachschäden einschließen.",
    ]
    if glass:
        lines.append("Der Mieter hat außerdem eine Glasversicherung abzuschließen und dem Vermieter nachzuweisen.")
    return lines


# Commercial property insurance: contents and glass.
PROPERTY_LINES = letter(
    *INSURER,
    US,
    [
        "Versicherungsschein zur Geschäftsinhaltsversicherung mit Glasversicherung",
        "Versicherungsschein-Nr.: GIV-2026-0099",
        "Versicherungsnehmer: Beispiel Fahrradwerkstatt",
        "Versicherungsort: Musterweg 3, 54321 Beispielstadt",
        "Versicherungssumme: 80.000,00 EUR",
        "Feuer, Leitungswasser und Einbruchdiebstahl sind mitversichert.",
        "Elementarschäden sind nicht versichert.",
        "Selbstbeteiligung: 10 % je Schadenfall",
        "Beitrag vierteljährlich: 96,00 EUR",
    ],
)

# A service contract in which the other party, not the workshop, must be insured.
SERVICE_LINES = [
    "SYNTHETISCH - kein echtes Dokument",
    "Dienstleistungsvertrag über die Buchhaltung",
    "Vertragsnummer: DV-2026-11",
    "zwischen Beispiel Fahrradwerkstatt (Auftraggeber)",
    "und Buchhaltung Muster GmbH (Auftragnehmer)",
    "§ 1 Vertragsbeginn: 01.03.2026",
    "§ 2 Vergütung: monatlich 180,00 EUR zzgl. Umsatzsteuer",
    "§ 3 Vertragslaufzeit: 12 Monate, Kündigungsfrist 3 Monate",
    "§ 4 Der Auftragnehmer verpflichtet sich, eine Berufshaftpflichtversicherung zu unterhalten.",
]

# A software subscription.
SOFTWARE_LINES = letter(
    "Werkstattsoftware Muster GmbH",
    "Datenweg 2 · 80331 München",
    US,
    [
        "Auftragsbestätigung zu Ihrem Software-Abo",
        "Kundennummer: WS-88120",
        "Vertragsnummer: ABO-2026-551",
        "Tarif: Werkstattplaner Team, Lizenz für 3 Nutzer",
        "Preis monatlich: 49,00 EUR",
        "Vertragsbeginn: 01.04.2026",
        "Mindestlaufzeit 12 Monate, verlängert sich um jeweils 12 Monate",
        "Kündigungsfrist: 1 Monat zum Laufzeitende",
    ],
)
