"""Read what a contract or an insurance policy states, in code.

No model is asked. A fact is taken only from a line that says what it is:
"Versicherungsnehmer: ...", "Jahresbeitrag: 480,00 EUR",
"Selbstbeteiligung je Schadenfall: 250,00 EUR", "Nicht versichert sind
...". Each keeps its page and its line. What no line states is left out.

Three things are read only where they belong:

- Coverage limits, deductibles, and exclusions only from insurance
  documents. "Die Haftung ist ausgeschlossen" in a service contract is
  not an exclusion of an insurance.
- Insurance requirements only from the other contracts: a lease that
  obliges the tenant to hold a business liability insurance. The duties
  of the policyholder in a policy are not requirements of this kind.
- Costs by the kind of contract: a premium in a policy, rent in a lease.

Rules like these miss wording they do not know. That is why every fact
shows its line, and why the findings built on them (coverage_checks.py)
never say more than "the documents state".
"""

import re
from decimal import Decimal
from pathlib import Path

from document_assistant.business_classifier import _lines, find_references
from document_assistant.business_documents import (
    COMMERCIAL_RENT,
    LIABILITY_INSURANCE,
    PROPERTY_INSURANCE,
    BusinessDocument,
    list_business_documents,
)
from document_assistant.business_event_detection import _CONTRACT_END, _PRICE, _START, _dated, _letter_date
from document_assistant.contracts import (
    ANY_LIABILITY,
    ANY_PROPERTY,
    BUSINESS_LIABILITY,
    CHANGE_NOTICE,
    CONTRACT_CATEGORIES,
    COST,
    COVER,
    DATE,
    DEDUCTIBLE,
    EXCLUSION,
    GENERAL,
    INCLUDED,
    LIMIT,
    ORIGINAL,
    OTHER_RISK,
    PARTY,
    PROFESSIONAL_LIABILITY,
    READER_VERSION,
    REFERENCE,
    REQUIREMENT,
    TERM,
    UNSPECIFIED,
    Fact,
    read_versions,
    save_record,
)
from document_assistant.document_store import DATABASE_PATH, get_document, resolve_database_path
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.sync_guard import run_when_changed

_Line = tuple[int, str]
_INSURANCE = (LIABILITY_INSURANCE, PROPERTY_INSURANCE)

# The more specific kind first: "Betriebshaftpflicht" before "Haftpflicht".
_COVERS: list[tuple[str, str]] = [
    (PROFESSIONAL_LIABILITY, r"berufshaftpflicht|vermögensschaden-?haftpflicht"),
    (BUSINESS_LIABILITY, r"betriebshaftpflicht"),
    ("glass", r"glasversicherung"),
    ("contents", r"inhaltsversicherung|geschäftsinhalt|betriebsinhalt|inventarversicherung"),
    ("building", r"gebäudeversicherung"),
    ("business_interruption", r"betriebsunterbrechungsversicherung|ertragsausfallversicherung"),
    ("electronics", r"elektronikversicherung"),
    (ANY_LIABILITY, r"haftpflicht"),
    (ANY_PROPERTY, r"sachversicherung|feuerversicherung"),
]
_RISKS: list[tuple[str, str]] = [
    ("personal_injury", r"personensch[aä]d|personen-\s"),
    ("property_damage", r"(?<!miet)sachsch[aä]d"),
    ("financial_loss", r"vermögenssch[aä]d"),
    ("rented_property", r"mietsachsch[aä]d|schäden an gemieteten"),
    ("key_loss", r"schlüsselverlust|abhandenkommen von schlüsseln"),
    ("environmental", r"umweltsch[aä]d|umwelthaftpflicht"),
    ("product", r"produkthaftpflicht|produktsch[aä]d"),
    ("fire", r"\bfeuer|\bbrand\b"),
    ("water", r"leitungswasser"),
    ("burglary", r"einbruch"),
    ("storm", r"\bsturm|hagel"),
    ("natural_hazards", r"elementar"),
    ("glass_breakage", r"glasbruch|glassch[aä]d"),
    ("interruption", r"betriebsunterbrechung|ertragsausfall"),
]
_ROLES: list[tuple[str, str]] = [
    ("insurer", r"versicherer"),
    ("policyholder", r"versicherungsnehmer(?:in)?"),
    ("landlord", r"vermieter(?:in)?"),
    ("tenant", r"mieter(?:in)?"),
    ("client", r"auftraggeber(?:in)?"),
    ("contractor", r"auftragnehmer(?:in)?|dienstleister|lieferant"),
    ("provider", r"anbieter|lizenzgeber"),
    ("customer", r"kunde|kundin|lizenznehmer"),
]
_ROLE_WORDS = "|".join(pattern for _, pattern in _ROLES)
# "Vermieter: Immobilien Muster KG" and "zwischen Immobilien Muster KG (Vermieter)".
_LABELLED_PARTY = re.compile(rf"^({_ROLE_WORDS})\s*:\s*(\S.*)$", re.IGNORECASE)
_NAMED_PARTY = re.compile(
    rf"^(?:zwischen|und|sowie)?\s*(\S.*?)\s*\(\s*(?:nachfolgend|im folgenden)?\s*[„\"“]?({_ROLE_WORDS})\b",
    re.IGNORECASE,
)
_OBLIGED = re.compile(rf"\b({_ROLE_WORDS})\b", re.IGNORECASE)

_NOTICE_WORDS = (
    r"nachtrag|änderungsmitteilung|vertragsänderung|änderungsvereinbarung|"
    r"mitteilung (?:über die|zur) (?:änderung|anpassung|beitragsanpassung)|beitragsanpassung|mieterhöhung|"
    r"preisanpassung"
)
_BASE_WORDS = r"versicherungsschein|\bpolice\b|vertrag\b|vertragsbestätigung"
_EFFECTIVE = r"gültig ab|wirksam ab|wirksam zum|mit wirkung|änderung zum|\bab dem\b|\bab \d|\bzum \d"

_COUNT = r"(?:\d{1,3}|ein(?:em|en|e|es)?|zwei|drei|vier|fünf|sechs|zwölf)"
_SPAN = rf"({_COUNT}\s+(?:tag|woche|monat|jahr)\w*)"
_TERMS: list[tuple[str, re.Pattern[str]]] = [
    ("notice_period", re.compile(rf"kündigungsfrist\D{{0,30}}?{_SPAN}|frist von\s+{_SPAN}[^.]*künd", re.IGNORECASE)),
    ("renewal", re.compile(rf"verlänger\w*\D{{0,40}}?{_SPAN}", re.IGNORECASE)),
    (
        "minimum_term",
        re.compile(rf"(?:mindest(?:vertrags)?laufzeit|vertragslaufzeit|festlaufzeit|laufzeit)\D{{0,20}}?{_SPAN}", re.I),
    ),
]

_MONEY = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?\s?(mio\.?|million(?:en)?|tsd\.?|tausend)?\s?(?:€|eur\b|euro\b)"
    r"|(?:€|\beur)\s?(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?(?![\d.])",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d{1,2}(?:,\d{1,2})?)\s?%")
_PERIODS: list[tuple[str, str]] = [
    ("quarterly", r"vierteljährlich|quartal"),
    ("half_yearly", r"halbjährlich"),
    ("monthly", r"monatlich|pro monat|je monat|/\s?monat|\bmonats"),
    ("yearly", r"jährlich|pro jahr|je jahr|/\s?jahr|\bjahres|p\.\s?a\."),
]
_COSTS: dict[str, list[tuple[str, str]]] = {
    "insurance": [("premium", r"beitrag|prämie")],
    "lease": [
        ("service_charges", r"nebenkosten|betriebskosten"),
        ("deposit", r"kaution|mietsicherheit"),
        ("rent", r"miete\b|mietzins"),
    ],
    "other": [("fee", r"vergütung|pauschale|entgelt|gebühr|abschlag|grundpreis|preis\b|\bbeitrag")],
}
_DEDUCTIBLE = r"selbstbeteiligung|selbstbehalt"
_NO_DEDUCTIBLE = r"(?:keine|ohne) (?:selbstbeteiligung|selbstbehalt)"
_LIMIT_WORDS = r"deckungssumme|versicherungssumme|höchstersatz|höchstentschädigung|sublimit|entschädigungsgrenze"
_EXCLUDES = (
    r"nicht (?:mehr )?(?:mit)?versichert|ausgeschlossen|ausschluss|ausschlüsse|kein versicherungsschutz|"
    r"vom versicherungsschutz ausgenommen|nicht gedeckt|nicht bestandteil"
)
_EXCLUSION_LIFTED = r"(?:ausschluss|ausgeschlossen)\b.*\b(?:entfällt|aufgehoben|gestrichen)|wieder (?:mit)?versichert"
_EXCLUSION_HEADING = (
    r"^(?:ausschlüsse|nicht versichert(?: sind)?|vom versicherungsschutz ausgeschlossen(?: sind)?)\s*:?$"
)
_LIST_ITEM = re.compile(r"^(?:[-–•*]|\d{1,2}[.)]|[a-z]\))\s+")
_INCLUDES = r"mitversichert|eingeschlossen|versichert (?:sind|ist)|gilt als versichert|versicherungsschutz besteht"
_INSURANCE_WORD = r"versicher|haftpflicht"
_DUTY = r"verpflichtet|\bmuss\b|\bmüssen\b|\bhat\b|\bhaben\b|obliegt"
_PREVIOUS = r"\bbisherig|\bbisher\b|\bvorherig"
# "Der Mieter hält eine Betriebshaftpflichtversicherung über ...": in a contract, the duty in one word.
_HOLDS = r"\b(?:hält|halten|unterhält|unterhalten)\b"
_ACT = (
    r"abschließ|abzuschließ|unterhalt|aufrechtzuerhalt|aufrecht zu erhalt|nachweis|nachzuweis|einschließ|"
    r"einzuschließ|umfass|vorzuhalt|vorhalt|abgedeckt|mitversichert"
)
# A line this long that does not end a sentence goes on in the next line.
_WRAPPED = 60
_MOST_LINES_IN_A_SENTENCE = 4


def _amounts_at(line: str) -> list[tuple[int, Decimal]]:
    """(where it starts, the amount) of each amount of money a line writes."""
    found = []
    for match in _MONEY.finditer(line):
        whole, cents, scale = (match.group(1), match.group(2), match.group(3)) if match.group(1) else (
            match.group(4), match.group(5), None
        )  # fmt: skip
        amount = Decimal(f"{whole.replace('.', '')}.{cents or '0'}")
        if scale:
            amount *= 1_000_000 if scale.lower().startswith("mi") else 1_000
        found.append((match.start(), amount.quantize(Decimal("0.01"))))
    return found


def amounts_in(line: str) -> list[Decimal]:
    """The amounts of money a line writes: 250,00 EUR, 3.000.000 EUR, 5 Mio. EUR."""
    return [amount for _, amount in _amounts_at(line)]


# Where a line that names several costs goes on to the next: "420,00 EUR zuzüglich 80,00 EUR Nebenkosten".
# A comma only before a space: "420,00" is one amount.
_NEXT_COST = re.compile(r",\s|;|\bzuzüglich\b|\bzzgl\.|\bplus\b|\bsowie\b|\bund\b", re.IGNORECASE)


def costs_in(patterns: list[tuple[str, str]], line: str) -> list[tuple[str, Decimal]]:
    """The costs a line states, as (name, amount); patterns are the names, the first preferred.

    A line that names one cost gives it its first amount. In a line that
    names several, as "Miete monatlich: 420,00 EUR zuzüglich 80,00 EUR
    Nebenkosten, zusammen 500,00 EUR", each part of the line gives the cost
    it names its own amount; an amount in a part that names no cost (the
    sum) is no cost.
    """
    lowered = line.lower()
    first = next((name for name, pattern in patterns if re.search(pattern, lowered)), None)
    amounts = _amounts_at(line)
    if first is None or not amounts:
        return []
    found: list[tuple[str, Decimal]] = []
    start = 0
    for end in [match.start() for match in _NEXT_COST.finditer(line)] + [len(line)]:
        part = lowered[start:end]
        named = next((name for name, pattern in patterns if re.search(pattern, part)), None)
        in_part = [amount for position, amount in amounts if start <= position < end]
        if named and in_part and named not in {name for name, _ in found}:
            found.append((named, in_part[0]))
        start = end
    # The parts did not pair them, as in "Nebenkosten: siehe Anlage, 80,00 EUR": the line as one.
    return found if found else [(first, amounts[0][1])]


def _ordered(patterns: list[tuple[str, str]], lowered: str) -> list[str]:
    """The names whose pattern is found, in the order they stand in the line."""
    hits = [(match.start(), name) for name, pattern in patterns if (match := re.search(pattern, lowered))]
    return [name for _, name in sorted(hits)]


def risks_in(line: str) -> list[str]:
    return _ordered(_RISKS, line.lower())


def covers_in(line: str) -> list[str]:
    """The kinds of insurance a line names; "Betriebshaftpflicht" is not also "Haftpflicht"."""
    lowered = line.lower()
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for name, pattern in _COVERS:
        for match in re.finditer(pattern, lowered):
            if any(start < match.end() and match.start() < end for start, end in taken):
                continue
            taken.append(match.span())
            found.append((match.start(), name))
            break
    return [name for _, name in sorted(found)]


def _role(word: str) -> str:
    lowered = word.lower()
    return next(name for name, pattern in _ROLES if re.fullmatch(pattern, lowered))


def document_kind_of(lines: list[_Line]) -> str:
    """A change notice if a word for one stands before any word for a policy or contract."""
    text = "\n".join(line for _, line in lines).lower()
    notice, base = re.search(_NOTICE_WORDS, text), re.search(_BASE_WORDS, text)
    return CHANGE_NOTICE if notice and (base is None or notice.start() < base.start()) else ORIGINAL


def _sentences(lines: list[_Line]) -> list[tuple[int, str, list[int]]]:
    """(page, text, line numbers) of the sentences: a long line that does not end one goes on."""
    sentences: list[tuple[int, str, list[int]]] = []
    open_one: tuple[int, str, list[int]] | None = None
    for number, (page, line) in enumerate(lines):
        if open_one and open_one[0] == page and len(open_one[2]) < _MOST_LINES_IN_A_SENTENCE:
            open_one = (page, f"{open_one[1]} {line}", [*open_one[2], number])
        else:
            if open_one:
                sentences.append(open_one)
            open_one = (page, line, [number])
        if line.endswith((".", ";", ":", "!", "?")) or len(line) < _WRAPPED:
            sentences.append(open_one)
            open_one = None
    if open_one:
        sentences.append(open_one)
    return sentences


class _Reader:
    def __init__(self, document: BusinessDocument, text: str) -> None:
        self.document = document
        self.text = text
        self.lines = _lines(text)
        self.insurance = document.category in _INSURANCE
        self.facts: list[Fact] = []
        # Lines of an insurance requirement: their amounts are not limits or costs.
        self.taken: set[int] = set()

    def add(self, kind: str, name: str, value: str, page: int | None, quote: str, **more) -> None:
        self.facts.append(Fact(kind, name, value, page, quote, **more))

    def parties(self) -> None:
        for page, line in self.lines:
            match = _LABELLED_PARTY.match(line)
            role, name = (match.group(1), match.group(2)) if match else ("", "")
            if not match and (named := _NAMED_PARTY.match(line)):
                name, role = named.group(1), named.group(2)
            name = name.strip(" ,;")
            if role and name and not re.search(_DUTY, name.lower()):
                self.add(PARTY, _role(role), name[:120], page, line)
        named_roles = {fact.name for fact in self.facts}
        metadata = self.document.metadata
        sender, recipient = ("insurer", "policyholder") if self.insurance else ("sender", "recipient")
        for role, value in ((sender, metadata.sender), (recipient, metadata.recipient)):
            if value and role not in named_roles:
                self.add(PARTY, role, value.value, value.page, value.quote)

    def references(self) -> None:
        for value in find_references(self.text):
            if value.label != "IBAN":
                self.add(REFERENCE, value.label, value.value, value.page, value.quote)

    def dates_and_terms(self, kind: str) -> None:
        found = {
            "start": next(iter(_dated(self.lines, _START, without=f"{_PRICE}|{_NOTICE_WORDS}")), None),
            "end": next(iter(_dated(self.lines, _CONTRACT_END, without=_PRICE)), None),
            "document_date": _letter_date(self.lines),
        }
        if kind == CHANGE_NOTICE:
            found["effective"] = next(iter(_dated(self.lines, _EFFECTIVE)), None)
        for name, dated in found.items():
            if dated:
                self.add(DATE, name, dated[2].isoformat(), dated[0], dated[1])
        for name, pattern in _TERMS:
            for page, line in self.lines:
                if match := pattern.search(line):
                    self.add(TERM, name, next(group for group in match.groups() if group), page, line)
                    break

    def requirements(self) -> None:
        """Clauses that oblige a party to hold an insurance, with what they ask of it."""
        last_cover = last_party = ""
        for page, sentence, numbers in _sentences(self.lines):
            lowered = sentence.lower()
            duty = re.search(_DUTY, lowered) and re.search(_ACT, lowered)
            # A policy is not obliged to hold itself: "hält" only states a duty in a contract.
            held = not self.insurance and re.search(_HOLDS, lowered)
            if not (re.search(_INSURANCE_WORD, lowered) and (duty or held)):
                continue
            covers = covers_in(sentence)
            if not covers:
                # "Die Versicherung muss ... einschließen" goes on about the one named before.
                covers = [last_cover or UNSPECIFIED]
            last_cover = covers[-1]
            amounts = amounts_in(sentence)
            obliged = _OBLIGED.search(sentence)
            last_party = _role(obliged.group(1)) if obliged else last_party
            for cover in covers:
                self.add(
                    REQUIREMENT,
                    cover,
                    # An amount is the minimum of one insurance; with two named, it is not known whose.
                    str(amounts[0]) if amounts and len(covers) == 1 else "",
                    page,
                    sentence,
                    risks=tuple(risks_in(sentence)),
                    party=last_party,
                )
            self.taken.update(numbers)

    def costs(self) -> None:
        group = "insurance" if self.insurance else "lease" if self.document.category == COMMERCIAL_RENT else "other"
        for number, (page, line) in enumerate(self.lines):
            lowered = line.lower()
            if number in self.taken or re.search(f"{_DEDUCTIBLE}|{_LIMIT_WORDS}|{_EXCLUDES}", lowered):
                continue
            # "Bisheriger Jahresbeitrag: 189,00 EUR" is the amount a change replaces, not a current cost.
            if re.search(_PREVIOUS, lowered):
                continue
            if self.insurance and risks_in(line):
                continue
            for name, amount in costs_in(_COSTS[group], line):
                period = "once" if name == "deposit" else next(
                    (period for period, pattern in _PERIODS if re.search(pattern, lowered)), ""
                )  # fmt: skip
                self.add(COST, name, str(amount), page, line, period=period)

    def cover(self) -> None:
        """What a policy insures: its kinds, limits, deductibles, and exclusions."""
        listing = False
        for page, line in self.lines:
            lowered = line.lower()
            if re.search(_EXCLUSION_HEADING, lowered):
                listing = True
                continue
            if listing and _LIST_ITEM.match(line):
                self._exclusion(page, line)
                continue
            listing = False
            risks, amounts = risks_in(line), amounts_in(line)
            if re.search(_EXCLUSION_LIFTED, lowered):
                for risk in risks:
                    self.add(INCLUDED, risk, "", page, line)
            elif re.search(_EXCLUDES, lowered):
                self._exclusion(page, line)
            elif re.search(_DEDUCTIBLE, lowered):
                percent = _PERCENT.search(line)
                if re.search(_NO_DEDUCTIBLE, lowered):
                    self.add(DEDUCTIBLE, "deductible", "0.00", page, line)
                elif amounts:
                    self.add(DEDUCTIBLE, "deductible", str(amounts[0]), page, line)
                elif percent:
                    self.add(DEDUCTIBLE, "deductible", f"{percent.group(1)} %", page, line)
            elif amounts and (risks or re.search(_LIMIT_WORDS, lowered)):
                # "Personenschäden 5 Mio. EUR, Sachschäden 1 Mio. EUR": each its own; else one amount for all.
                targets = risks or [GENERAL]
                values = amounts if len(amounts) == len(targets) else [amounts[0]] * len(targets)
                for risk, amount in zip(targets, values, strict=True):
                    self.add(LIMIT, risk, str(amount), page, line)
            elif risks and re.search(_INCLUDES, lowered):
                for risk in risks:
                    self.add(INCLUDED, risk, "", page, line)
            elif not amounts and re.search(r"versicherung|nachtrag", lowered):
                for name in covers_in(line):
                    self.add(COVER, name, "", page, line)

    def _exclusion(self, page: int, line: str) -> None:
        for risk in risks_in(line) or [OTHER_RISK]:
            self.add(EXCLUSION, risk, line, page, line)


def read_contract(document: BusinessDocument, text: str) -> tuple[str, list[Fact]]:
    """(what the document is within its contract, what it states)."""
    reader = _Reader(document, text)
    kind = document_kind_of(reader.lines)
    reader.parties()
    reader.references()
    reader.dates_and_terms(kind)
    if reader.insurance:
        reader.cover()
    else:
        reader.requirements()
    reader.costs()
    return kind, reader.facts


def record_contract(document: BusinessDocument, text: str, database_path: Path = DATABASE_PATH) -> bool:
    """Read a business document as a contract and keep what it states; False if it is none."""
    if document.category not in CONTRACT_CATEGORIES:
        return False
    kind, facts = read_contract(document, text)
    save_record(document.document_id, kind, facts, database_path)
    return True


def sync_contracts(database_path: Path = DATABASE_PATH) -> int:
    """Read the contracts that were not read yet, or by older rules; return how many.

    Documents are read when they are added. This catches the rest:
    documents added before contracts existed, documents a person has
    since set to a contract category, and everything again after the
    rules changed (READER_VERSION). Skipped when nothing was written since
    the last sync (sync_guard.py).
    """
    return run_when_changed(
        "contracts", resolve_database_path(database_path), lambda: _sync_contracts(database_path), READER_VERSION
    )


def _sync_contracts(database_path: Path) -> int:
    known = read_versions(database_path)
    read = 0
    for document in list_business_documents(database_path):
        if document.category not in CONTRACT_CATEGORIES or known.get(document.document_id) == READER_VERSION:
            continue
        saved = get_document(document.document_id, database_path)
        try:
            text = extract_pdf_text(saved.pdf_bytes) if saved else ""
        except PdfDocumentError:
            text = ""
        read += record_contract(document, text, database_path)
    return read
