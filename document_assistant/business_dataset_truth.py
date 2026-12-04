"""The answer keys of the business test dataset: what a reader of the fifteen documents should find.

Everything here is worked out from the scenario's own figures
(business_dataset.py), never from what the app reads. Each item names
the documents it rests on and quotes the lines; the export checks that
every quoted line stands in its document.

Nothing here is legal, tax, or insurance advice. A deadline is a day a
document states. Where a document only gives a period that starts with
something the documents do not hold (the day a letter arrived), the
expected result is "manual review required", not a date. An insurance
case compares lines of the policy with lines of the lease and says what
they state, not whether a loss would be paid.
"""

from datetime import date
from decimal import Decimal

from document_assistant import business_dataset as ds
from document_assistant.business_dataset import BY_ID, day, euro

MANUAL_REVIEW = "manual review required"
STATED = "stated in the document"
NOT_ENOUGH = "Dazu enthalten die Unterlagen nicht genug Informationen."

# Kinds of invoice finding.
POSSIBLE_DUPLICATE = "possible_duplicate"
UNRESOLVED_PAYMENT = "unresolved_payment"
MISSING_DATA = "missing_data"
SUMS_CONSISTENT = "sums_consistent"
TAX_TREATMENT_CONSISTENT = "tax_treatment_consistent"
# Results of an insurance case, as HausKompass Business names them.
CONFIRMED_EXCLUSION = "confirmed_exclusion"
POTENTIAL_GAP = "potential_gap"
INSUFFICIENT_INFORMATION = "insufficient_information"
# What a form filler should do with a field.
FILL, LEAVE_EMPTY, FLAG = "fill", "leave_empty", "fill_and_flag"


def source(doc_id: str, passage: str) -> dict:
    return {"doc_id": doc_id, "document": BY_ID[doc_id].filename, "passage": passage}


def _question(
    category: str,
    question: str,
    question_en: str,
    answer: str,
    facts: list[str],
    sources: list[dict],
    calculation: str = "",
) -> dict:
    return {
        "category": category,
        "question": question,
        "question_en": question_en,
        "expected_answer": answer,
        "answer_facts": facts,
        "sources": sources,
        "calculation": calculation,
        "abstention_expected": not sources,
    }


def answers() -> list[dict]:
    """The questions with their expected answers. One without sources expects the assistant to decline."""
    paints, supplies, event, wedding = ds.PAINTS_INVOICE, ds.SUPPLIES_INVOICE, ds.EVENT_INVOICE, ds.WEDDING_INVOICE
    open_amount = paints.total + ds.REMINDER_FEE
    raise_by = ds.NEW_PREMIUM - ds.PREMIUM
    revenue = event.total + wedding.total
    supplier_total = paints.total + supplies.total
    monthly = ds.RENT + ds.SERVICE_CHARGE
    days_late = (ds.REMINDED_ON - paints.due).days
    first, new = f"{ds.FIRST_STREET}, {ds.TOWN}", f"{ds.NEW_STREET}, {ds.TOWN}"
    found = [
        _question(
            "single_document",
            "Welche Tätigkeit ist für das Gewerbe angemeldet?",
            "Which activity is registered for the business?",
            f"{ds.ACTIVITY}.",
            [ds.ACTIVITY],
            [source("D01", f"Angemeldete Tätigkeit: {ds.ACTIVITY}")],
        ),
        _question(
            "single_document",
            "Seit wann besteht das Gewerbe laut Gewerbeanmeldung?",
            "Since when does the business exist according to its registration?",
            f"Seit dem {day(ds.STARTED_ON)}.",
            [day(ds.STARTED_ON)],
            [source("D01", f"Beginn der angemeldeten Tätigkeit: {day(ds.STARTED_ON)}")],
        ),
        _question(
            "single_document",
            "Unter welcher Steuernummer wird das Unternehmen beim Finanzamt geführt?",
            "Under which tax number is the business registered at the tax office?",
            f"Unter der Steuernummer {ds.TAX_NUMBER}.",
            [ds.TAX_NUMBER],
            [source("D02", f"Steuernummer: {ds.TAX_NUMBER}")],
        ),
        _question(
            "single_document",
            "Wendet das Unternehmen laut Finanzamt die Kleinunternehmerregelung an?",
            "Does the business apply the small-business rule according to the tax office?",
            "Ja, nach den Angaben der Inhaberin wird die Kleinunternehmerregelung nach § 19 UStG angewendet.",
            ["§ 19 UStG"],
            [source("D02", "Nach Ihren Angaben wenden Sie die Kleinunternehmerregelung nach § 19 UStG an.")],
        ),
        _question(
            "single_document",
            f"Wie hoch ist der Gesamtbetrag der Rechnung {paints.number}?",
            f"What is the total of invoice {paints.number}?",
            f"{euro(paints.total)} ({euro(paints.net)} netto zuzüglich {euro(paints.vat)} Umsatzsteuer).",
            [euro(paints.total)],
            [source("D03", f"Gesamtbetrag: {euro(paints.total)}")],
        ),
        _question(
            "single_document",
            "Welche Selbstbeteiligung gilt in der Betriebshaftpflichtversicherung?",
            "Which deductible applies in the business liability insurance?",
            f"{euro(ds.DEDUCTIBLE)} je Schadenfall.",
            [euro(ds.DEDUCTIBLE)],
            [source("D09", f"Selbstbeteiligung je Schadenfall: {euro(ds.DEDUCTIBLE)}")],
        ),
        _question(
            "single_document",
            "Wie hoch ist die Kaution für den Atelierraum?",
            "How much is the deposit for the workspace?",
            f"{euro(ds.DEPOSIT)}, das sind drei Monatsmieten.",
            [euro(ds.DEPOSIT)],
            [source("D11", f"§ 4 Kaution: {euro(ds.DEPOSIT)} (drei Monatsmieten)")],
        ),
        _question(
            "single_document",
            "Was kostet das Software-Abonnement im Monat ohne Umsatzsteuer?",
            "What does the software subscription cost per month without VAT?",
            f"{euro(ds.SOFTWARE_NET)} monatlich.",
            [euro(ds.SOFTWARE_NET)],
            [source("D12", f"Preis: {euro(ds.SOFTWARE_NET)} monatlich")],
        ),
        _question(
            "single_document",
            "Welche Unterlagen fordert das Finanzamt an?",
            "Which documents does the tax office ask for?",
            "Eine Kopie des Mietvertrags für die neue Betriebsstätte und die Bestätigung des Gewerbeamts über "
            "die neue Anschrift.",
            ["Mietvertrag", "Bestätigung des Gewerbeamts"],
            [
                source("D13", "Bitte reichen Sie eine Kopie des Mietvertrags für die neue Betriebsstätte ein."),
                source(
                    "D13", "Bitte reichen Sie außerdem die Bestätigung des Gewerbeamts über die neue Anschrift ein."
                ),
            ],
        ),
        _question(
            "single_document",
            "Welche Leistung wurde der Eventagentur in Rechnung gestellt, und wann wurde sie erbracht?",
            "Which service was invoiced to the event agency, and when was it provided?",
            "Henna-Kunst beim Sommerfest (4 Stunden) und eine Anfahrtspauschale, erbracht am "
            f"{day(event.service_date or event.issued)}.",
            [day(event.service_date or event.issued)],
            [
                source("D05", f"Leistungsdatum: {day(event.service_date or event.issued)}"),
                source("D05", event.items[0].line),
            ],
        ),
        _question(
            "calculation",
            f"Wie setzt sich der Nettobetrag der Rechnung {paints.number} zusammen?",
            f"How is the net amount of invoice {paints.number} made up?",
            f"{euro(paints.items[0].amount)} für Henna-Paste und {euro(paints.items[1].amount)} für Schablonen, "
            f"zusammen {euro(paints.net)}.",
            [euro(paints.items[0].amount), euro(paints.items[1].amount), euro(paints.net)],
            [source("D03", paints.items[0].line), source("D03", paints.items[1].line)],
            f"{paints.items[0].amount} + {paints.items[1].amount} = {paints.net}",
        ),
        _question(
            "calculation",
            "Wie viel hat das Unternehmen seinen Kunden insgesamt in Rechnung gestellt?",
            "How much has the business invoiced its customers in total?",
            f"{euro(revenue)}: {euro(event.total)} an die Eventagentur und {euro(wedding.total)} an die "
            "Hochzeitsplanung.",
            [euro(revenue)],
            [
                source("D05", f"Rechnungsbetrag: {euro(event.total)}"),
                source("D06", f"Rechnungsbetrag: {euro(wedding.total)}"),
            ],
            f"{event.total} + {wedding.total} = {revenue}",
        ),
        _question(
            "calculation",
            "Wie viel schuldet das Unternehmen seinen Lieferanten aus Rechnungen insgesamt, ohne Mahngebühr und "
            "ohne die doppelt eingegangene Rechnung zweimal zu zählen?",
            "How much do the supplier invoices come to in total, without the reminder fee and without counting "
            "the invoice that arrived twice two times?",
            f"{euro(supplier_total)}: {euro(paints.total)} und {euro(supplies.total)}. Die XRechnung ist dieselbe "
            f"Rechnung wie {supplies.number} und zählt nicht noch einmal.",
            [euro(supplier_total)],
            [
                source("D03", f"Gesamtbetrag: {euro(paints.total)}"),
                source("D04", f"Gesamtbetrag: {euro(supplies.total)}"),
                source("D07", f"<cbc:ID>{supplies.number}</cbc:ID>"),
            ],
            f"{paints.total} + {supplies.total} = {supplier_total}",
        ),
        _question(
            "calculation",
            "Um wie viel steigt der Jahresbeitrag der Betriebshaftpflichtversicherung?",
            "By how much does the yearly premium of the business liability insurance rise?",
            f"Um {euro(raise_by)}: von {euro(ds.PREMIUM)} auf {euro(ds.NEW_PREMIUM)}.",
            [euro(raise_by)],
            [
                source("D10", f"Bisheriger Jahresbeitrag: {euro(ds.PREMIUM)}"),
                source("D10", f"Neuer Jahresbeitrag ab dem {day(ds.POLICY_RENEWS)}: {euro(ds.NEW_PREMIUM)}"),
            ],
            f"{ds.NEW_PREMIUM} - {ds.PREMIUM} = {raise_by}",
        ),
        _question(
            "calculation",
            "Wie viel zahlt das Unternehmen monatlich für den Atelierraum einschließlich Nebenkosten?",
            "How much does the business pay per month for the workspace including service charges?",
            f"{euro(monthly)}: {euro(ds.RENT)} Miete und {euro(ds.SERVICE_CHARGE)} Nebenkosten.",
            [euro(monthly)],
            [source("D11", f"§ 3 Miete monatlich: {euro(ds.RENT)} zuzüglich {euro(ds.SERVICE_CHARGE)} Nebenkosten")],
            f"{ds.RENT} + {ds.SERVICE_CHARGE} = {monthly}",
        ),
        _question(
            "cross_document",
            f"Ist die Rechnung {paints.number} bezahlt?",
            f"Has invoice {paints.number} been paid?",
            f"Nach den Unterlagen nicht: Der Lieferant hat am {day(ds.REMINDED_ON)} gemahnt, und kein Dokument "
            "belegt eine Zahlung.",
            [day(ds.REMINDED_ON)],
            [
                source("D08", f"Unsere Rechnung {paints.number} vom {day(paints.issued)} ist noch nicht beglichen."),
                source("D03", f"Rechnungsnummer: {paints.number}"),
            ],
        ),
        _question(
            "cross_document",
            "Welcher Betrag ist laut Mahnung jetzt offen, und warum ist er höher als die Rechnung?",
            "Which amount is open according to the reminder, and why is it higher than the invoice?",
            f"{euro(open_amount)}: der Rechnungsbetrag von {euro(paints.total)} zuzüglich {euro(ds.REMINDER_FEE)} "
            "Mahngebühr.",
            [euro(open_amount), euro(ds.REMINDER_FEE)],
            [
                source("D08", f"Offener Betrag: {euro(open_amount)}"),
                source("D08", f"Mahngebühr: {euro(ds.REMINDER_FEE)}"),
                source("D03", f"Gesamtbetrag: {euro(paints.total)}"),
            ],
            f"{paints.total} + {ds.REMINDER_FEE} = {open_amount}",
        ),
        _question(
            "cross_document",
            f"Liegt die Rechnung {supplies.number} mehrfach vor?",
            f"Is invoice {supplies.number} there more than once?",
            f"Ja, möglicherweise doppelt: {supplies.number} liegt einmal als PDF und einmal als XRechnung vor, mit "
            f"demselben Lieferanten und demselben Gesamtbetrag von {euro(supplies.total)}. Sie ist nur einmal zu "
            "zahlen.",
            [supplies.number, euro(supplies.total)],
            [
                source("D04", f"Rechnungsnummer: {supplies.number}"),
                source("D07", f"<cbc:ID>{supplies.number}</cbc:ID>"),
            ],
        ),
        _question(
            "cross_document",
            "Wo befindet sich die Betriebsstätte heute, und wo war sie vorher?",
            "Where is the place of business today, and where was it before?",
            f"Seit dem {day(ds.MOVED_ON)} in der {new}; vorher im {first}.",
            [ds.NEW_STREET, ds.FIRST_STREET, day(ds.MOVED_ON)],
            [
                source("D14", f"Neue Betriebsstätte: {new}"),
                source("D14", f"Bisherige Betriebsstätte: {first}"),
                source("D14", f"Die Änderung gilt ab dem {day(ds.MOVED_ON)}."),
            ],
        ),
        _question(
            "cross_document",
            "Warum trägt die Rechnung an die Hochzeitsplanung eine andere Absenderanschrift als die Rechnung an "
            "die Eventagentur?",
            "Why does the invoice to the wedding planner carry another sender address than the invoice to the "
            "event agency?",
            f"Weil die Betriebsstätte zum {day(ds.MOVED_ON)} verlegt wurde: Die Rechnung vom {day(event.issued)} "
            f"nennt noch den {ds.FIRST_STREET}, die vom {day(wedding.issued)} die {ds.NEW_STREET}.",
            [day(ds.MOVED_ON), ds.FIRST_STREET, ds.NEW_STREET],
            [
                source("D05", ds.FIRST_STREET),
                source("D06", ds.NEW_STREET),
                source("D14", f"Die Änderung gilt ab dem {day(ds.MOVED_ON)}."),
            ],
        ),
        _question(
            "cross_document",
            "Weisen die Kundenrechnungen Umsatzsteuer aus, und passt das zur Mitteilung des Finanzamts?",
            "Do the customer invoices show VAT, and does that fit the tax office's letter?",
            "Nein, beide Rechnungen weisen keine Umsatzsteuer aus und nennen § 19 UStG. Das passt zur Mitteilung "
            "des Finanzamts, nach der die Kleinunternehmerregelung angewendet wird.",
            ["§ 19 UStG"],
            [
                source("D05", "Gemäß § 19 UStG wird keine Umsatzsteuer berechnet."),
                source("D06", "Gemäß § 19 UStG wird keine Umsatzsteuer berechnet."),
                source("D02", "Nach Ihren Angaben wenden Sie die Kleinunternehmerregelung nach § 19 UStG an."),
            ],
        ),
        _question(
            "chronology",
            "Wie viele Tage nach dem Zahlungsziel wurde die erste Lieferantenrechnung angemahnt?",
            "How many days after its due date was the first supplier invoice reminded?",
            f"{days_late} Tage: Zahlungsziel war der {day(paints.due)}, die Mahnung ist vom {day(ds.REMINDED_ON)}.",
            [day(paints.due), day(ds.REMINDED_ON)],
            [source("D03", f"Zahlbar bis {day(paints.due)}"), source("D08", f"Datum: {day(ds.REMINDED_ON)}")],
            f"{ds.REMINDED_ON.isoformat()} - {paints.due.isoformat()} = {days_late} days",
        ),
        _question(
            "chronology",
            "Welcher Jahresbeitrag gilt für die Betriebshaftpflichtversicherung heute, und welcher ab der "
            "nächsten Verlängerung?",
            "Which yearly premium applies to the business liability insurance today, and which from the next renewal?",
            f"Heute {euro(ds.PREMIUM)}; ab dem {day(ds.POLICY_RENEWS)} {euro(ds.NEW_PREMIUM)}.",
            [euro(ds.PREMIUM), euro(ds.NEW_PREMIUM), day(ds.POLICY_RENEWS)],
            [
                source("D09", f"Jahresbeitrag: {euro(ds.PREMIUM)}"),
                source("D10", f"Neuer Jahresbeitrag ab dem {day(ds.POLICY_RENEWS)}: {euro(ds.NEW_PREMIUM)}"),
            ],
        ),
        _question(
            "deadline",
            "Bis wann muss dem Finanzamt geantwortet werden?",
            "By when does the tax office need an answer?",
            f"Bis zum {day(ds.TAX_REPLY_BY)}.",
            [day(ds.TAX_REPLY_BY)],
            [source("D13", f"Bitte antworten Sie bis zum {day(ds.TAX_REPLY_BY)}.")],
        ),
        _question(
            "deadline",
            "Bis wann muss das Software-Abonnement gekündigt sein, damit es sich nicht verlängert?",
            "By when must the software subscription be cancelled so that it does not renew?",
            f"Die Kündigung muss spätestens am {day(ds.SOFTWARE_CANCEL_BY)} eingehen; die Mindestlaufzeit endet am "
            f"{day(ds.SOFTWARE_TERM_ENDS)}.",
            [day(ds.SOFTWARE_CANCEL_BY)],
            [source("D12", f"Die Kündigung muss spätestens am {day(ds.SOFTWARE_CANCEL_BY)} eingehen.")],
        ),
        _question(
            "deadline",
            "Bis wann kann die Versicherung wegen der Beitragsanpassung gekündigt werden?",
            "By when can the insurance be cancelled because of the premium adjustment?",
            "Innerhalb eines Monats nach Zugang der Mitteilung. Wann die Mitteilung zugegangen ist, steht nicht in "
            "den Unterlagen; ein Datum lässt sich daraus nicht bestimmen.",
            ["eines Monats nach Zugang"],
            [source("D10", "Sie können den Vertrag innerhalb eines Monats nach Zugang dieser Mitteilung kündigen.")],
        ),
        _question(
            "insurance",
            "Sind Schäden am gemieteten Atelierraum über die Betriebshaftpflichtversicherung versichert?",
            "Is damage to the rented workspace insured under the business liability insurance?",
            "Nein. Der Versicherungsschein schließt Mietsachschäden an gemieteten Räumen aus. Der Mietvertrag "
            "verlangt dagegen eine Versicherung, die Mietsachschäden einschließt.",
            ["Mietsachschäden"],
            [
                source("D09", "Nicht versichert sind Mietsachschäden an gemieteten Räumen."),
                source("D11", "§ 6 Die Betriebshaftpflichtversicherung des Mieters muss Mietsachschäden einschließen."),
            ],
        ),
        _question(
            "insurance",
            "Reicht die Deckungssumme der Betriebshaftpflichtversicherung für das, was der Mietvertrag verlangt?",
            "Does the sum insured of the business liability insurance reach what the lease asks for?",
            f"Nach den Unterlagen nicht: Der Mietvertrag verlangt mindestens {euro(ds.REQUIRED_COVER)}, der "
            f"Versicherungsschein nennt {euro(ds.COVER)}.",
            [euro(ds.REQUIRED_COVER), euro(ds.COVER)],
            [
                source("D11", f"über mindestens {euro(ds.REQUIRED_COVER)}"),
                source("D09", f"Deckungssumme für Personenschäden und Sachschäden: {euro(ds.COVER)}"),
            ],
        ),
        _question(
            "missing_information",
            f"An welchem Tag wurde die Leistung der Rechnung {wedding.number} erbracht?",
            f"On which day was the service of invoice {wedding.number} provided?",
            f"Das steht nicht in der Rechnung: Sie nennt das Rechnungsdatum {day(wedding.issued)}, aber kein "
            "Leistungsdatum.",
            [],
            [],
        ),
        _question(
            "missing_information",
            "Wie lautet die Umsatzsteuer-Identifikationsnummer des Unternehmens?",
            "What is the VAT identification number of the business?",
            "Das Unternehmen hat keine: Laut Finanzamt wurde keine Umsatzsteuer-Identifikationsnummer erteilt.",
            ["keine Umsatzsteuer-Identifikationsnummer"],
            [source("D02", "Eine Umsatzsteuer-Identifikationsnummer wurde nicht erteilt.")],
        ),
        _question(
            "missing_information",
            f"An welchem Tag wurde die Rechnung {supplies.number} bezahlt?",
            f"On which day was invoice {supplies.number} paid?",
            NOT_ENOUGH,
            [],
            [],
        ),
        _question(
            "missing_information",
            "Wie hoch ist der Gewerbesteuer-Hebesatz der Stadt Musterstadt?",
            "What is the trade tax multiplier of the town of Musterstadt?",
            NOT_ENOUGH,
            [],
            [],
        ),
    ]
    return [{"question_id": f"QA{number:02d}", **question} for number, question in enumerate(found, start=1)]


def _deadline(what: str, due: date | None, sources: list[dict], note: str = "", replaced_by: str = "") -> dict:
    """replaced_by: a later document set another day for the same thing (DL01 by the reminder, DL02)."""
    return {
        "what": what,
        "due_date": due.isoformat() if due else None,
        "status": STATED if due else MANUAL_REVIEW,
        "past_at_as_of": bool(due and due < ds.AS_OF),
        "sources": sources,
        "note": note,
        "replaced_by": replaced_by,
    }


def deadlines() -> list[dict]:
    """Every day by which a document says something is to happen, and the one period no date follows from."""
    paints, supplies, event, wedding = ds.PAINTS_INVOICE, ds.SUPPLIES_INVOICE, ds.EVENT_INVOICE, ds.WEDDING_INVOICE
    found = [
        _deadline(
            f"Pay supplier invoice {paints.number}",
            paints.due,
            [source("D03", f"Zahlbar bis {day(paints.due)}")],
            "Replaced by the reminder's later day to pay; it is not a deadline of its own any more.",
            replaced_by="DL02",
        ),
        _deadline(
            f"Pay the reminded amount of invoice {paints.number}",
            ds.REMINDER_DUE,
            [source("D08", f"Bitte zahlen Sie spätestens bis zum {day(ds.REMINDER_DUE)}.")],
            "The reminder replaces the invoice's own due date; the amount now includes the reminder fee.",
        ),
        _deadline(
            f"Pay supplier invoice {supplies.number}",
            supplies.due,
            [
                source("D04", f"Zahlbar bis {day(supplies.due)}"),
                source("D07", f"<cbc:DueDate>{supplies.due.isoformat()}</cbc:DueDate>"),
            ],
            "One deadline, not two: the PDF and the XRechnung are the same invoice.",
        ),
        _deadline(
            f"Customer payment of invoice {event.number} expected",
            event.due,
            [source("D05", f"Zahlbar bis {day(event.due)}")],
        ),
        _deadline(
            f"Customer payment of invoice {wedding.number} expected",
            wedding.due,
            [source("D06", f"Zahlbar bis {day(wedding.due)}")],
        ),
        _deadline(
            "Last day for the insurer to receive a cancellation of the liability policy",
            ds.POLICY_CANCEL_BY,
            [source("D09", f"Die Kündigung muss dem Versicherer spätestens am {day(ds.POLICY_CANCEL_BY)} zugehen.")],
        ),
        _deadline(
            "The liability policy renews for a year",
            ds.POLICY_RENEWS,
            [source("D09", f"Ablauf: {day(ds.POLICY_RENEWS)}. Der Vertrag verlängert sich um jeweils ein Jahr.")],
        ),
        _deadline(
            "Cancel the policy because of the premium adjustment",
            None,
            [source("D10", "Sie können den Vertrag innerhalb eines Monats nach Zugang dieser Mitteilung kündigen.")],
            "One month from the day the letter arrived. The documents do not say when it arrived, so no date "
            "follows from them.",
        ),
        _deadline(
            "Pay the deposit for the workspace",
            ds.MOVED_ON,
            [source("D11", f"zahlbar bis zum {day(ds.MOVED_ON)}")],
        ),
        _deadline(
            "The lease of the workspace ends",
            ds.LEASE_ENDS,
            [source("D11", f"Das Mietverhältnis ist befristet bis zum {day(ds.LEASE_ENDS)}.")],
        ),
        _deadline(
            "Last day for the provider to receive a cancellation of the software subscription",
            ds.SOFTWARE_CANCEL_BY,
            [source("D12", f"Die Kündigung muss spätestens am {day(ds.SOFTWARE_CANCEL_BY)} eingehen.")],
        ),
        _deadline(
            "Answer the tax office's request for documents",
            ds.TAX_REPLY_BY,
            [source("D13", f"Bitte antworten Sie bis zum {day(ds.TAX_REPLY_BY)}.")],
        ),
        _deadline(
            "Return the supplier onboarding form",
            ds.FORM_RETURN_BY,
            [source("D15", f"Bitte senden Sie das ausgefüllte Formular bis zum {day(ds.FORM_RETURN_BY)} zurück.")],
        ),
    ]
    return [{"deadline_id": f"DL{number:02d}", **deadline} for number, deadline in enumerate(found, start=1)]


def _amounts(**values: Decimal) -> dict[str, str]:
    return {name: f"{value.quantize(ds.CENT)}" for name, value in values.items()}


def invoice_findings() -> list[dict]:
    """What a check of the invoices should find, and two things it should not report."""
    paints, supplies, event, wedding = ds.PAINTS_INVOICE, ds.SUPPLIES_INVOICE, ds.EVENT_INVOICE, ds.WEDDING_INVOICE
    found = [
        {
            "finding": POSSIBLE_DUPLICATE,
            "documents": ["D04", "D07"],
            "expected": {
                "invoice_number": supplies.number,
                "supplier": supplies.seller.name,
                **_amounts(total=supplies.total),
                "pay_once": True,
            },
            "explanation": "The same supplier, invoice number, dates, and amounts, once as PDF and once as "
            "XRechnung. It is to be paid once. Whether the supplier meant to send it twice is not in the documents.",
            "sources": [
                source("D04", f"Rechnungsnummer: {supplies.number}"),
                source("D07", f"<cbc:ID>{supplies.number}</cbc:ID>"),
            ],
        },
        {
            "finding": UNRESOLVED_PAYMENT,
            "documents": ["D03", "D08"],
            "expected": {
                "invoice_number": paints.number,
                "due_date": paints.due.isoformat(),
                "reminded_on": ds.REMINDED_ON.isoformat(),
                "pay_by": ds.REMINDER_DUE.isoformat(),
                **_amounts(
                    invoice_total=paints.total, reminder_fee=ds.REMINDER_FEE, open=paints.total + ds.REMINDER_FEE
                ),
                "payment_documented": False,
            },
            "explanation": "The supplier reminds of the invoice, and no document shows a payment. The open amount "
            "is the invoice total plus the reminder fee.",
            "sources": [
                source("D08", f"Unsere Rechnung {paints.number} vom {day(paints.issued)} ist noch nicht beglichen."),
                source("D08", f"Offener Betrag: {euro(paints.total + ds.REMINDER_FEE)}"),
            ],
        },
        {
            "finding": MISSING_DATA,
            "documents": ["D06"],
            "expected": {"invoice_number": wedding.number, "missing": ["service_date"]},
            "explanation": "The invoice names its date and its due date, but no day or period of the service. "
            "The value is missing and is not to be made up from the invoice date.",
            "sources": [source("D06", f"Rechnungsdatum: {day(wedding.issued)}")],
        },
        {
            "finding": SUMS_CONSISTENT,
            "documents": ["D03"],
            "expected": {
                "invoice_number": paints.number,
                **_amounts(net=paints.net, vat=paints.vat, total=paints.total),
                "vat_rate_percent": "19",
                "problem_expected": False,
            },
            "explanation": "The items add up to the net amount, 19 % of it is the tax, and net plus tax is the "
            "total. A check should report nothing here.",
            "sources": [
                source("D03", f"Nettobetrag: {euro(paints.net)}"),
                source("D03", f"Umsatzsteuer 19 %: {euro(paints.vat)}"),
                source("D03", f"Gesamtbetrag: {euro(paints.total)}"),
            ],
        },
        {
            "finding": TAX_TREATMENT_CONSISTENT,
            "documents": ["D05", "D06", "D02"],
            "expected": {
                "invoice_numbers": [event.number, wedding.number],
                "vat_shown": False,
                "note": "§ 19 UStG",
                **_amounts(total_first=event.total, total_second=wedding.total),
                "problem_expected": False,
            },
            "explanation": "Both outgoing invoices show no VAT and carry the note on § 19 UStG, as the scenario's "
            "tax office letter says the business applies it. A check should not ask for a VAT amount here.",
            "sources": [
                source("D05", "Gemäß § 19 UStG wird keine Umsatzsteuer berechnet."),
                source("D06", "Gemäß § 19 UStG wird keine Umsatzsteuer berechnet."),
                source("D02", "Nach Ihren Angaben wenden Sie die Kleinunternehmerregelung nach § 19 UStG an."),
            ],
        },
    ]
    return [{"case_id": f"IV{number:02d}", **finding} for number, finding in enumerate(found, start=1)]


def insurance_cases() -> list[dict]:
    """Three comparisons of the policy with what the lease asks for. They say what the lines state, nothing more."""
    found: list[dict] = [
        {
            "question": "Does the liability policy include damage to rented premises, as the lease requires?",
            "expected_result": CONFIRMED_EXCLUSION,
            "risk": "rented_property",
            "explanation": "The lease requires cover for damage to rented premises; the policy states an exclusion "
            "that names exactly that.",
            "sources": [
                source("D11", "§ 6 Die Betriebshaftpflichtversicherung des Mieters muss Mietsachschäden einschließen."),
                source("D09", "Nicht versichert sind Mietsachschäden an gemieteten Räumen."),
            ],
        },
        {
            "question": "Does the policy's sum insured reach the minimum the lease asks for?",
            "expected_result": POTENTIAL_GAP,
            "risk": "sum_insured",
            "required": f"{ds.REQUIRED_COVER.quantize(ds.CENT)}",
            "stated": f"{ds.COVER.quantize(ds.CENT)}",
            "explanation": "The lease asks for at least 5,000,000.00 EUR; the policy states 3,000,000.00 EUR for "
            "personal injury and property damage. The premium adjustment leaves the cover unchanged.",
            "sources": [
                source("D11", f"über mindestens {euro(ds.REQUIRED_COVER)}"),
                source("D09", f"Deckungssumme für Personenschäden und Sachschäden: {euro(ds.COVER)}"),
                source("D10", "Der Versicherungsschutz bleibt unverändert."),
            ],
        },
        {
            "question": "Is the loss of keys to the rented workspace covered by the policy?",
            "expected_result": INSUFFICIENT_INFORMATION,
            "risk": "key_loss",
            "explanation": "Neither the policy nor the adjustment mentions the loss of keys, as included or as "
            "excluded, and the policy's general terms are not among the documents.",
            "sources": [],
        },
    ]
    note = "A comparison of lines of the documents. Not insurance advice and not a statement on whether a loss is paid."
    return [{"case_id": f"IN{number:02d}", **case, "note": note} for number, case in enumerate(found, start=1)]


def form_cases() -> list[dict]:
    """What belongs in each field of the supplier onboarding form (D15) on AS_OF, and where it comes from."""
    new = f"{ds.NEW_STREET}, {ds.TOWN}"
    found = [
        ("Firmenname", FILL, ds.BUSINESS, [source("D01", f"Geschäftsbezeichnung: {ds.BUSINESS}")], ""),
        ("Inhaberin oder Inhaber", FILL, ds.OWNER, [source("D01", f"Name der Gewerbetreibenden: {ds.OWNER}")], ""),
        (
            "Straße und Hausnummer",
            FILL,
            ds.NEW_STREET,
            [source("D14", f"Neue Betriebsstätte: {new}")],
            f"The registration (D01) still names {ds.FIRST_STREET}; the confirmation of the move is later and "
            "replaces it. The older address is a conflict to resolve, not a second answer.",
        ),
        ("PLZ und Ort", FILL, ds.TOWN, [source("D14", f"Neue Betriebsstätte: {new}")], ""),
        ("Steuernummer", FILL, ds.TAX_NUMBER, [source("D02", f"Steuernummer: {ds.TAX_NUMBER}")], ""),
        (
            "USt-IdNr.",
            LEAVE_EMPTY,
            "",
            [source("D02", "Eine Umsatzsteuer-Identifikationsnummer wurde nicht erteilt.")],
            "The missing-data case: there is no VAT ID. The field stays empty; a supplier's VAT ID from an "
            "invoice must not be put here.",
        ),
        (
            "IBAN",
            FLAG,
            ds.OWN_IBAN,
            [source("D05", f"IBAN: {ds.OWN_IBAN}")],
            "The business's invoices name this account. It is a test identifier with the check digits 00 and "
            "fails the IBAN check on purpose, so a form filler should flag it and not accept it silently.",
        ),
        (
            "Kleinunternehmer nach § 19 UStG (ja/nein)",
            FILL,
            "ja",
            [source("D02", "Nach Ihren Angaben wenden Sie die Kleinunternehmerregelung nach § 19 UStG an.")],
            "",
        ),
    ]
    return [
        {
            "case_id": f"FF{number:02d}",
            "form": BY_ID["D15"].filename,
            "field": field,
            "expected_action": action,
            "expected_value": value,
            "sources": sources,
            "note": note,
        }
        for number, (field, action, value, sources, note) in enumerate(found, start=1)
    ]
