"""German income-tax deduction categories the tax page can suggest.

The AI only sorts costs from a document into these categories; every
percentage, cap, and tax reduction is applied here, in code. The values were
checked for the tax years in RULES_CHECKED_FOR and must be reviewed when the
law changes.

label, condition, and missing_proof are shown to the user and translated;
examples is written for the AI and stays in English. form names the part of
the German return (ELSTER) and legal_basis the law; both stay in German.
"""

from dataclasses import dataclass

RULES_CHECKED_FOR = (2025, 2026)
NOT_DEDUCTIBLE = "not_deductible"

KEEP_THE_RECEIPT = "Keep the receipt, statement, or bank record that shows the amount paid."
LABOUR_COSTS_NEEDED = (
    "Only the labour costs count. Ask for an invoice or, as a tenant, a "
    "§ 35a certificate from your landlord that shows them separately, and "
    "pay by bank transfer, not in cash."
)


@dataclass(frozen=True)
class TaxRule:
    rule_id: str
    label: str
    form: str
    legal_basis: str
    examples: str
    condition: str
    missing_proof: str = KEEP_THE_RECEIPT
    # Share of the amount that counts, and a yearly cap on the counted sum.
    share: float = 1.0
    yearly_cap: float | None = None
    # Deductions from the tax itself (§ 35a): rate and largest reduction.
    credit_rate: float | None = None
    max_credit: float | None = None
    # Only the labour part of the amount counts, never materials.
    labour_only: bool = False

    @property
    def reduces_tax_directly(self) -> bool:
        return self.credit_rate is not None


TAX_RULES: dict[str, TaxRule] = {
    rule.rule_id: rule
    for rule in [
        TaxRule(
            rule_id="household_minijob",
            label="Household mini-job",
            form="Anlage Haushaltsnahe Aufwendungen",
            legal_basis="§ 35a Abs. 1 EStG",
            examples="Wages and levies for a household help employed as a "
            "mini-job (Minijob im Privathaushalt, Haushaltsscheckverfahren), "
            "e.g. the yearly statement of the Minijob-Zentrale.",
            condition="20 % of the costs come off your tax, at most 510 EUR a year.",
            share=1.0,
            credit_rate=0.2,
            max_credit=510.0,
        ),
        TaxRule(
            rule_id="household_services",
            label="Household services",
            form="Anlage Haushaltsnahe Aufwendungen",
            legal_basis="§ 35a Abs. 2 EStG",
            examples="Services in or for the household by a company or self-"
            "employed person: cleaning, stair and building cleaning "
            "(Treppenhausreinigung, Gebäudereinigung), caretaker (Hausmeister), "
            "gardening (Gartenpflege), winter service (Winterdienst), care and "
            "nursing at home, pet sitting at home. In a service charge statement "
            "(Nebenkostenabrechnung) the tenant's share of these costs counts.",
            condition="20 % of the labour costs come off your tax, at most 4,000 "
            "EUR a year. Paid by bank transfer against an invoice; for tenants, "
            "the service charge statement or a § 35a certificate.",
            missing_proof=LABOUR_COSTS_NEEDED,
            credit_rate=0.2,
            max_credit=4000.0,
            labour_only=True,
        ),
        TaxRule(
            rule_id="craftsman_services",
            label="Craftsman services",
            form="Anlage Haushaltsnahe Aufwendungen",
            legal_basis="§ 35a Abs. 3 EStG",
            examples="Repairs, maintenance, and modernisation in the home by "
            "tradespeople: painters, plumbers, electricians, chimney sweep "
            "(Schornsteinfeger), heating maintenance (Heizungswartung), smoke "
            "alarm or lift maintenance, appliance repair at home. In a service "
            "charge statement the tenant's share of these costs counts.",
            condition="20 % of the labour costs come off your tax, at most 1,200 "
            "EUR a year. Materials do not count, nor work paid in cash or "
            "funded by public subsidies.",
            missing_proof=LABOUR_COSTS_NEEDED,
            credit_rate=0.2,
            max_credit=1200.0,
            labour_only=True,
        ),
        TaxRule(
            rule_id="energy_renovation",
            label="Energy-efficient renovation",
            form="Anlage Energetische Maßnahmen",
            legal_basis="§ 35c EStG",
            examples="Insulation, new windows or doors, a new heating system, "
            "or ventilation in a home the owner lives in, done by a specialist "
            "company.",
            condition="Only for a home you own and live in that is more than 10 "
            "years old. 20 % of the costs come off your tax, spread over three "
            "years, at most 40,000 EUR in total. You need the specialist "
            "company's official certificate.",
        ),
        TaxRule(
            rule_id="health_care_insurance",
            label="Health and long-term care insurance",
            form="Anlage Vorsorgeaufwand",
            legal_basis="§ 10 Abs. 1 Nr. 3 EStG",
            examples="Contributions to health insurance (Krankenversicherung) "
            "and long-term care insurance (Pflegeversicherung) for basic cover, "
            "including private health insurance.",
            condition="Contributions for basic cover count in full. Contributions "
            "taken from your salary are reported by your employer; enter "
            "the ones you pay yourself.",
        ),
        TaxRule(
            rule_id="other_insurance",
            label="Other personal insurance",
            form="Anlage Vorsorgeaufwand",
            legal_basis="§ 10 Abs. 1 Nr. 3a EStG",
            examples="Personal liability (Privathaftpflicht), accident "
            "(Unfallversicherung), disability (Berufsunfähigkeit), term life "
            "insurance (Risikolebensversicherung), unemployment insurance, and "
            "the liability part of car insurance (Kfz-Haftpflicht).",
            condition="These count together with health insurance up to 1,900 "
            "EUR a year (2,800 EUR if you pay your health insurance entirely "
            "yourself). Health insurance often uses up this limit already.",
            missing_proof="Ask your insurer which part of the premium is for "
            "liability or other deductible cover, for example the car "
            "liability part.",
        ),
        TaxRule(
            rule_id="retirement_contributions",
            label="Retirement savings",
            form="Anlage Vorsorgeaufwand / Anlage AV",
            legal_basis="§ 10 Abs. 1 Nr. 2 EStG, § 10a EStG",
            examples="Contributions to a basic pension (Rürup-Rente), voluntary "
            "statutory pension contributions, and Riester pension contracts.",
            condition="Basic pension contributions count up to a high yearly "
            "maximum; Riester contributions go on Anlage AV, up to 2,100 EUR "
            "including the state allowance.",
        ),
        TaxRule(
            rule_id="church_tax",
            label="Church tax",
            form="Anlage Sonderausgaben",
            legal_basis="§ 10 Abs. 1 Nr. 4 EStG",
            examples="Church tax (Kirchensteuer) paid, for example after a tax "
            "assessment or as advance payments, minus refunds.",
            condition="Church tax you paid in the year counts in full, minus any "
            "refunds. Church tax taken from your salary is reported by your "
            "employer.",
        ),
        TaxRule(
            rule_id="donations",
            label="Donations and membership fees",
            form="Anlage Sonderausgaben",
            legal_basis="§ 10b EStG",
            examples="Donations and membership fees to charities, churches, "
            "and political parties with a donation receipt "
            "(Zuwendungsbestätigung, Spendenbescheinigung).",
            condition="Count up to 20 % of your total income. For more than 300 "
            "EUR per donation you need the official donation receipt.",
        ),
        TaxRule(
            rule_id="childcare",
            label="Childcare",
            form="Anlage Kind",
            legal_basis="§ 10 Abs. 1 Nr. 5 EStG",
            examples="Fees for daycare (Kita, Krippe, Kindergarten, Hort), a "
            "childminder (Tagesmutter), or a babysitter for a child under 14. "
            "Not meals or tuition.",
            condition="80 % of the costs count, at most 4,800 EUR per child and "
            "year, for children under 14. Paid by bank transfer against an "
            "invoice; meals do not count.",
            share=0.8,
        ),
        TaxRule(
            rule_id="school_fees",
            label="Private school fees",
            form="Anlage Kind",
            legal_basis="§ 10 Abs. 1 Nr. 9 EStG",
            examples="School fees (Schulgeld) for a private school leading to a "
            "recognised qualification, without boarding, meals, or tutoring.",
            condition="30 % of the fees count, at most 5,000 EUR per child and "
            "year. Boarding and meals do not count.",
            share=0.3,
        ),
        TaxRule(
            rule_id="work_telecom",
            label="Internet and phone for work",
            form="Anlage N",
            legal_basis="§ 9 Abs. 1 EStG, R 9.1 Abs. 5 LStR",
            examples="Internet, landline, and mobile phone bills of an employee "
            "who also uses the line for work.",
            condition="Only if you also use it for work. Without detailed proof, "
            "20 % of the bills count, at most 20 EUR a month.",
            share=0.2,
            yearly_cap=240.0,
        ),
        TaxRule(
            rule_id="work_costs",
            label="Other work-related costs",
            form="Anlage N",
            legal_basis="§ 9 EStG",
            examples="Work equipment (laptop, desk, specialist books, work "
            "clothes), training courses, union and professional association "
            "fees, job applications, work-related moves, and the work-related "
            "part of tax advice fees.",
            condition="Your work-related costs only lower your tax once together "
            "they exceed the 1,230 EUR flat allowance. Equipment over 952 EUR "
            "is spread over several years.",
        ),
        TaxRule(
            rule_id="extraordinary_costs",
            label="Extraordinary costs",
            form="Anlage Außergewöhnliche Belastungen",
            legal_basis="§ 33 EStG",
            examples="Costs of illness not reimbursed (doctor, dentist, "
            "medicines on prescription, glasses, therapy), care home or care "
            "costs, disability-related costs, funeral costs not covered by the "
            "estate, and replacing essential household goods after a disaster.",
            condition="Count only for the part above a reasonable burden "
            "(zumutbare Belastung) of 1 to 7 % of your income, depending on "
            "income and family. Reimbursements are subtracted.",
        ),
        TaxRule(
            rule_id="support_payments",
            label="Support for relatives",
            form="Anlage Unterhalt",
            legal_basis="§ 33a Abs. 1 EStG",
            examples="Maintenance paid to a relative you are legally obliged to "
            "support, such as parents or a child without child benefit.",
            condition="Count up to the basic allowance (Grundfreibetrag) per "
            "person and year, reduced by the person's own income.",
        ),
    ]
}

# Shown to the AI so it reports these instead of guessing a category.
NOT_DEDUCTIBLE_EXAMPLES = (
    "Household contents insurance (Hausrat), building insurance on the "
    "family home (Wohngebäude), the comprehensive or partial cover part of car "
    "insurance (Kasko), private legal expenses insurance (Rechtsschutz), "
    "electricity, gas, and water used, rent itself, broadcasting fees "
    "(Rundfunkbeitrag), fines, late fees and reminder fees, and private tax "
    "advice."
)
