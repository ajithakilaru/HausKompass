"""The five forms of a business workspace: which fields each has, in code.

No model is asked which fields a form has. The layout of GewA 1 and
GewA 2 is that of Anlage 1 and 2 of the Gewerbeanzeigeverordnung, read
from the scans published at gesetze-im-internet.de (GEWA_SOURCE); a
Gewerbeamt may hand out its own print of it. Only the fields a sole
proprietor fills in are prepared; FormSpec.not_covered names the rest.

The Fragebogen zur steuerlichen Erfassung is filed in ELSTER only: its
spec is a worksheet to prepare the entries, not the questionnaire, and
its labels are the app's own, not ELSTER's.
"""

from dataclasses import dataclass
from datetime import date

from document_assistant.business_profile import NO, UNKNOWN, YES

TEXT = "text"
CHOICE = "choice"

# Where the layout of GewA 1 and GewA 2 was read, and when.
GEWA_SOURCE = "Anlage 1 und 2 der Gewerbeanzeigeverordnung (GewAnzV), gesetze-im-internet.de"
GEWA_READ_ON = date(2026, 12, 2)

YES_NO = ((YES, "Yes"), (NO, "No"))


@dataclass(frozen=True)
class FormFieldSpec:
    key: str
    # In English; translated where it is shown.
    label: str
    # The field as the official form prints it, in German; not translated.
    official: str = ""
    # The fact that fills it (business_form_facts.py).
    fact: str = ""
    kind: str = TEXT
    # Of a choice: (value, label in English).
    options: tuple[tuple[str, str], ...] = ()
    required: bool = False
    # What a value must look like: a key of _CHECKS.
    check: str = ""
    # Shown only when another field has one of these values.
    shown_if: tuple[str, tuple[str, ...]] | None = None
    # A person must confirm what they enter here before it is used.
    confirm: bool = False
    # Finds the field among those of an uploaded PDF, by its label or name.
    pdf: str = ""
    help: str = ""


@dataclass(frozen=True)
class FormSpec:
    key: str
    title: str
    fields: tuple[FormFieldSpec, ...]
    # What the form is for and what the app does not do; translated.
    note: str
    # A blank PDF of the form can be uploaded and filled in: fillable, or printed with lines to write on.
    takes_pdf: bool = False
    # For Gewerbetreibende only.
    trade_only: bool = False
    # Filed in ELSTER: there is a worksheet, and nothing to submit.
    worksheet_only: bool = False
    # Fields of the official form the app leaves to the person, as printed.
    not_covered: str = ""


_OWNER = (
    FormFieldSpec(
        "last_name",
        "Proprietor's surname (legal name)",
        "4 Name",
        "owner_last_name",
        required=True,
        pdf=r"^(?:4\s*)?name\b(?!.*gesch)|familienname|nachname",
    ),
    FormFieldSpec(
        "first_names", "Proprietor's first names", "5 Vornamen", "owner_first_names", required=True, pdf=r"vorname"
    ),
)
_REGISTER = (
    FormFieldSpec(
        "in_register",
        "Entered in the commercial register (e. K.)",
        fact="commercial_register",
        kind=CHOICE,
        options=(*YES_NO, (UNKNOWN, "I don't know")),
        required=True,
        help="A question of the app, not a field of the form: it decides whether fields 1 and 2 apply.",
    ),
    FormFieldSpec(
        "registered_name",
        "Name entered in the register, with legal form",
        "1 Im Handelsregister eingetragener Name mit Rechtsform",
        required=True,
        shown_if=("in_register", (YES,)),
        pdf=r"eingetragener name",
    ),
    FormFieldSpec(
        "register_entry",
        "Place and number of the register entry",
        "2 Ort und Nummer des Eintrages im Handelsregister",
        required=True,
        shown_if=("in_register", (YES,)),
        pdf=r"ort und (?:nr|nummer)",
    ),
    FormFieldSpec(
        "trading_name",
        "Trading name, if it differs from the legal name",
        "3 Name des Geschäfts (Geschäftsbezeichnung)",
        "business_name",
        pdf=r"name des gesch|geschäftsbezeichnung|betriebsbezeichnung|firmenname",
    ),
)
_PERSON = (
    FormFieldSpec("birth_date", "Date of birth", "8 Geburtsdatum", required=True, check="date", pdf=r"geburtsdatum"),
    FormFieldSpec(
        "birth_place", "Place and country of birth", "9 Geburtsort und -land", required=True, pdf=r"geburtsort"
    ),
    FormFieldSpec("nationality", "Nationality", "10 Staatsangehörigkeit(en)", required=True, pdf=r"staatsangeh"),
    FormFieldSpec(
        "home_address",
        "Home address",
        "11 Anschrift der Wohnung",
        required=True,
        check="address",
        pdf=r"anschrift der wohnung|wohnung",
        help="Your private address. The app does not take it from the business address.",
    ),
)
# "Datum", or "Ort, Datum" as a flat form prints it.
_SIGNED_ON = r"^(?:\d+\s*)?(?:ort,?\s*(?:und\s*)?)?datum$"
_SIGNED = FormFieldSpec("signed_on", "Date of signing", "Datum", "today", required=True, check="date", pdf=_SIGNED_ON)

GEWA1 = FormSpec(
    "gewa1",
    "Gewerbe-Anmeldung (GewA 1)",
    (
        *_REGISTER,
        *_OWNER,
        *_PERSON,
        FormFieldSpec(
            "site_address",
            "Address of the business premises",
            "15 Betriebsstätte",
            "site_address",
            required=True,
            check="address",
            pdf=r"betriebsst",
        ),
        FormFieldSpec("site_phone", "Phone", "15 (Mobil-)Telefonnummer", "phone", check="phone", pdf=r"telefon"),
        FormFieldSpec("site_email", "Business e-mail", "15 E-Mail-Adresse", "email", check="email", pdf=r"e-?mail"),
        FormFieldSpec(
            "activity",
            "Registered activity",
            "18 Angemeldete Tätigkeit",
            "activity",
            required=True,
            pdf=r"angemeldete tätigkeit",
        ),
        FormFieldSpec(
            "side_business",
            "Run as a side business for now",
            "19 Wird die Tätigkeit (vorerst) im Nebenerwerb betrieben?",
            kind=CHOICE,
            options=YES_NO,
            required=True,
        ),
        FormFieldSpec(
            "start_date",
            "Date the activity begins",
            "20 Datum des Beginns der angemeldeten Tätigkeit",
            "start_date",
            required=True,
            check="date",
            pdf=r"beginn",
        ),
        FormFieldSpec(
            "business_kind",
            "Kind of business",
            "21 Art des angemeldeten Betriebes",
            kind=CHOICE,
            required=True,
            options=(
                ("industrie", "Industrie"),
                ("handwerk", "Handwerk"),
                ("handel", "Handel"),
                ("sonstiges", "Sonstiges"),
            ),
        ),
        FormFieldSpec(
            "staff_full_time",
            "People working full-time at the start, without the owner",
            "22 Zahl der bei Geschäftsaufnahme tätigen Personen: Vollzeit",
            check="number",
            pdf=r"vollzeit",
        ),
        FormFieldSpec(
            "staff_part_time",
            "People working part-time at the start, without the owner",
            "22 Zahl der bei Geschäftsaufnahme tätigen Personen: Teilzeit",
            check="number",
            pdf=r"teilzeit",
        ),
        FormFieldSpec(
            "reason",
            "Reason for the registration",
            "25 Grund",
            kind=CHOICE,
            required=True,
            options=(
                ("neugruendung", "Neugründung"),
                ("verlegung", "Verlegung des Betriebs aus einem anderen Meldebezirk"),
                ("rechtsform", "Wechsel der Rechtsform"),
                ("uebernahme", "Übernahme (Erbfolge, Kauf oder Pacht)"),
            ),
        ),
        FormFieldSpec(
            "previous_owner",
            "Name of the previous trader or business",
            "26 Name des früheren Gewerbetreibenden oder früherer Firmenname",
            required=True,
            shown_if=("reason", ("uebernahme", "rechtsform")),
            pdf=r"früheren gewerbetreibenden",
        ),
        FormFieldSpec(
            "permit",
            "Is there a permit, if the activity needs one?",
            "28 Liegt eine Erlaubnis vor?",
            kind=CHOICE,
            options=YES_NO,
        ),
        FormFieldSpec(
            "permit_details",
            "Date of issue and issuing authority of the permit",
            "28 Ausstellungsdatum und erteilende Behörde",
            required=True,
            shown_if=("permit", (YES,)),
            pdf=r"erteilende behörde",
        ),
        FormFieldSpec(
            "craft_card",
            "Is there a Handwerkskarte?",
            "29 Liegt eine Handwerkskarte vor?",
            kind=CHOICE,
            options=YES_NO,
            required=True,
            shown_if=("business_kind", ("handwerk",)),
        ),
        _SIGNED,
    ),
    "The notification of a new trade to the Gewerbeamt. The app prepares the entries; you sign and hand "
    "in the form yourself.",
    takes_pdf=True,
    trade_only=True,
    not_covered="6, 7, 12-14, 16, 17, 23, 24, 27, 30, 31, 33 (Unterschrift)",
)

RELOCATION = "relocation"
NEW_ACTIVITY = "activity"
OTHER_CHANGE = "other"
GEWA2 = FormSpec(
    "gewa2",
    "Gewerbe-Ummeldung (GewA 2)",
    (
        FormFieldSpec(
            "change",
            "What changes?",
            kind=CHOICE,
            required=True,
            options=(
                (RELOCATION, "The business premises move within the municipality"),
                (NEW_ACTIVITY, "The activity changes or is extended"),
                (OTHER_CHANGE, "Something else"),
            ),
            help="A question of the app, not a field of the form: it decides which fields apply.",
        ),
        *_REGISTER,
        *_OWNER,
        *_PERSON,
        FormFieldSpec(
            "new_site_address",
            "New address of the business premises",
            "15 Betriebsstätte",
            required=True,
            check="address",
            shown_if=("change", (RELOCATION,)),
            confirm=True,
            pdf=r"^(?:15\s*)?betriebsst|betriebsstätte \(neu\)",
            help="The address after the move. The app does not know it: enter it and confirm it.",
        ),
        FormFieldSpec(
            "previous_site_address",
            "Previous address of the business premises",
            "17 Frühere Betriebsstätte",
            "site_address",
            required=True,
            check="address",
            shown_if=("change", (RELOCATION,)),
            pdf=r"frühere betriebsst|betriebsstätte \(bisher\)",
        ),
        FormFieldSpec(
            "site_address",
            "Address of the business premises",
            "15 Betriebsstätte",
            "site_address",
            required=True,
            check="address",
            shown_if=("change", (NEW_ACTIVITY, OTHER_CHANGE)),
            pdf=r"^(?:15\s*)?betriebsst|betriebsstätte \(neu\)",
        ),
        FormFieldSpec(
            "new_activity",
            "Activity newly carried out",
            "18 Neu ausgeübte Tätigkeit",
            required=True,
            shown_if=("change", (NEW_ACTIVITY,)),
            confirm=True,
            pdf=r"neu ausgeübte|tätigkeit nach der änderung",
        ),
        FormFieldSpec(
            "continued_activity",
            "Activity carried on as before",
            "19 Weiterhin ausgeübte Tätigkeit",
            "activity",
            required=True,
            pdf=r"weiterhin ausgeübte",
        ),
        FormFieldSpec(
            "other_reasons",
            "Other reasons for the notification",
            "20 Sonstige Gründe für die Ummeldung",
            required=True,
            shown_if=("change", (RELOCATION, OTHER_CHANGE)),
            pdf=r"sonstige gründe",
            help="The form's own example: Verlegung der Betriebsstätte innerhalb der Gemeinde.",
        ),
        FormFieldSpec(
            "changed_on",
            "Date of the change",
            "21 Datum der Änderung",
            required=True,
            check="date",
            pdf=r"datum der änderung",
        ),
        FormFieldSpec(
            "staff_full_time",
            "People working full-time, without the owner",
            "22 Zahl der bei Ummeldung tätigen Personen: Vollzeit",
            check="number",
            pdf=r"vollzeit",
        ),
        FormFieldSpec(
            "staff_part_time",
            "People working part-time, without the owner",
            "22 Zahl der bei Ummeldung tätigen Personen: Teilzeit",
            check="number",
            pdf=r"teilzeit",
        ),
        _SIGNED,
    ),
    "The notification of a change to a registered trade: a move within the municipality, or a changed "
    "activity. The app prepares the entries; you sign and hand in the form yourself.",
    takes_pdf=True,
    trade_only=True,
    not_covered="6, 7, 12-14, 16, 23-28, 30 (Unterschrift)",
)

_ADDRESS = (
    FormFieldSpec("street", "Street and house number", fact="site_street", required=True, pdf=r"stra(?:ß|ss)e"),
    FormFieldSpec(
        "postal_code",
        "Postal code",
        fact="site_postal_code",
        required=True,
        check="postal_code",
        pdf=r"postleitzahl|\bplz\b",
    ),
    FormFieldSpec("city", "City", fact="site_city", required=True, pdf=r"\bort\b|stadt"),
)
SUPPLIER = FormSpec(
    "supplier",
    "Supplier onboarding form",
    (
        FormFieldSpec(
            "legal_name",
            "Proprietor's legal name (first and last name)",
            fact="owner_name",
            required=True,
            pdf=r"^inhaber",
            help="An Einzelunternehmen is its owner: contracts and invoices are in this name.",
        ),
        FormFieldSpec(
            "trading_name",
            "Trading name, if it differs from the legal name",
            fact="business_name",
            pdf=r"firmenname|^firma\b|geschäftsbezeichnung|betriebsbezeichnung",
        ),
        FormFieldSpec("legal_form", "Legal form", fact="legal_form", required=True, pdf=r"rechtsform"),
        *_ADDRESS,
        FormFieldSpec(
            "in_register",
            "Entered in the commercial register (e. K.)",
            fact="commercial_register",
            kind=CHOICE,
            options=(*YES_NO, (UNKNOWN, "I don't know")),
        ),
        FormFieldSpec(
            "register_entry",
            "Place and number of the register entry",
            required=True,
            shown_if=("in_register", (YES,)),
            pdf=r"registernummer|handelsregister",
        ),
        FormFieldSpec(
            "tax_number",
            "Tax number (Steuernummer)",
            fact="tax_number",
            required=True,
            check="tax_number",
            pdf=r"steuernummer|steuer-nr",
        ),
        FormFieldSpec(
            "small_business",
            "Small-business rule (Kleinunternehmerregelung, § 19 UStG)",
            fact="small_business",
            kind=CHOICE,
            options=(*YES_NO, (UNKNOWN, "I don't know")),
            required=True,
        ),
        FormFieldSpec(
            "vat_id",
            "VAT ID (USt-IdNr.)",
            fact="vat_id",
            check="vat_id",
            shown_if=("small_business", (NO, UNKNOWN)),
            pdf=r"ust-?id|umsatzsteuer-?identifikation",
        ),
        FormFieldSpec("iban", "IBAN", fact="iban", required=True, check="iban", pdf=r"\biban\b"),
        FormFieldSpec("account_holder", "Account holder", required=True, pdf=r"kontoinhaber"),
        FormFieldSpec("email", "Business e-mail", fact="email", required=True, check="email", pdf=r"e-?mail"),
        FormFieldSpec("phone", "Phone", fact="phone", check="phone", pdf=r"telefon"),
        FormFieldSpec("signed_on", "Date of signing", fact="today", required=True, check="date", pdf=_SIGNED_ON),
    ),
    "The details a customer asks of a new supplier. Customers use their own forms: upload the customer's "
    "form to fill it in, or copy the values into it. The app sends nothing.",
    takes_pdf=True,
)

THIRD_PARTY = "third_party"
OWN_PROPERTY = "own"
CLAIM = FormSpec(
    "claim",
    "Insurance claim notification",
    (
        FormFieldSpec("insurer", "Insurer", fact="insurer", required=True, pdf=r"^versicherer\b|^versicherung\b"),
        FormFieldSpec(
            "policy_number",
            "Policy number",
            fact="policy_number",
            required=True,
            pdf=r"versicherungs-?(?:nummer|schein)|police|vertragsnummer",
        ),
        FormFieldSpec(
            "policyholder",
            "Policyholder",
            fact="policyholder",
            required=True,
            pdf=r"versicherungsnehmer|^name\s*/\s*firma|^firma\b",
        ),
        *_ADDRESS,
        FormFieldSpec("phone", "Phone", fact="phone", check="phone", pdf=r"telefon"),
        FormFieldSpec("email", "Business e-mail", fact="email", check="email", pdf=r"e-?mail"),
        FormFieldSpec(
            "loss_date",
            "Date of the damage",
            required=True,
            check="date",
            pdf=r"schadentag|schadendatum|datum des schadens",
        ),
        FormFieldSpec("loss_place", "Place of the damage", required=True, pdf=r"schadenort|ort des schadens"),
        FormFieldSpec("what_happened", "What happened", required=True, pdf=r"hergang|schadenschilderung"),
        FormFieldSpec(
            "who",
            "Who suffered the damage?",
            kind=CHOICE,
            required=True,
            options=((THIRD_PARTY, "Someone else"), (OWN_PROPERTY, "The business itself")),
        ),
        FormFieldSpec(
            "third_party",
            "Name and address of the injured party",
            required=True,
            shown_if=("who", (THIRD_PARTY,)),
            pdf=r"anspruchsteller|geschädigte",
        ),
        FormFieldSpec("amount", "Estimated amount of the damage", pdf=r"schadenhöhe|höhe des schadens|betrag"),
        FormFieldSpec("police", "Was the police informed?", kind=CHOICE, options=YES_NO, required=True),
        FormFieldSpec(
            "police_reference",
            "File reference of the police",
            required=True,
            shown_if=("police", (YES,)),
            pdf=r"polizei",
        ),
        FormFieldSpec("signed_on", "Date of signing", fact="today", required=True, check="date", pdf=_SIGNED_ON),
    ),
    "What an insurer needs to know about a damage. The app prepares the notification and sends nothing: "
    "you report the claim to the insurer yourself. It does not say whether the damage is covered.",
    takes_pdf=True,
)

ELSTER = FormSpec(
    "elster",
    "Fragebogen zur steuerlichen Erfassung (ELSTER): preparation worksheet",
    (
        FormFieldSpec("last_name", "Proprietor's surname (legal name)", fact="owner_last_name", required=True),
        FormFieldSpec("first_names", "Proprietor's first names", fact="owner_first_names", required=True),
        FormFieldSpec("birth_date", "Date of birth", required=True, check="date"),
        FormFieldSpec(
            "tax_id",
            "Tax identification number (IdNr.)",
            required=True,
            check="tax_id",
            help="Your personal 11-digit number. The app does not know it and does not guess it.",
        ),
        FormFieldSpec("home_address", "Home address", required=True, check="address"),
        FormFieldSpec("trading_name", "Trading name, if it differs from the legal name", fact="business_name"),
        FormFieldSpec(
            "site_address", "Address of the business premises", fact="site_address", required=True, check="address"
        ),
        FormFieldSpec("activity", "Business activity or industry", fact="activity", required=True),
        FormFieldSpec("start_date", "Business start date", fact="start_date", required=True, check="date"),
        FormFieldSpec("iban", "IBAN", fact="iban", required=True, check="iban"),
        FormFieldSpec("email", "Business e-mail", fact="email", check="email"),
        FormFieldSpec("phone", "Phone", fact="phone", check="phone"),
        FormFieldSpec(
            "small_business",
            "Small-business rule (Kleinunternehmerregelung, § 19 UStG)",
            fact="small_business",
            kind=CHOICE,
            options=(*YES_NO, (UNKNOWN, "I don't know")),
            required=True,
            help="Your own decision, with tax consequences. The app does not make it for you.",
        ),
        FormFieldSpec("revenue_first_year", "Expected revenue in the year of the start (your estimate)", required=True),
        FormFieldSpec("revenue_next_year", "Expected revenue in the following year (your estimate)", required=True),
        FormFieldSpec("profit_first_year", "Expected profit in the year of the start (your estimate)", required=True),
        FormFieldSpec("wants_vat_id", "Do you need a VAT ID (USt-IdNr.)?", kind=CHOICE, options=YES_NO, required=True),
        FormFieldSpec("employs_staff", "Will you employ staff?", kind=CHOICE, options=YES_NO, required=True),
        FormFieldSpec(
            "staff_from",
            "Date the first employee starts",
            required=True,
            check="date",
            shown_if=("employs_staff", (YES,)),
        ),
    ),
    "The questionnaire is filed in ELSTER, online, and nowhere else. This is a worksheet to collect your "
    "entries before you log in. It is not the questionnaire, it cannot be submitted, and the wording in "
    "ELSTER may differ.",
    worksheet_only=True,
)
# Options that are the German wording of the official form: shown as printed, not translated.
OFFICIAL_WORDING = frozenset(
    {
        "Industrie",
        "Handwerk",
        "Handel",
        "Sonstiges",
        "Neugründung",
        "Verlegung des Betriebs aus einem anderen Meldebezirk",
        "Wechsel der Rechtsform",
        "Übernahme (Erbfolge, Kauf oder Pacht)",
    }
)
FORMS: dict[str, FormSpec] = {form.key: form for form in (GEWA1, GEWA2, SUPPLIER, CLAIM, ELSTER)}
