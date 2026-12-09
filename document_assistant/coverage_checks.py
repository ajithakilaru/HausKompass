"""Compare what contracts require with what the policies in the workspace state.

A lease can oblige the tenant to hold a business liability insurance with
a minimum amount. Each such clause is compared, in code, with the
policies among the workspace's documents, and gets one of five results:

- Confirmed exclusion: a policy document states an exclusion that names
  the required risk.
- Potential gap: the policy states an amount below the required one.
- Possible overlap: two policies with different numbers are the same
  kind of insurance.
- Insufficient information: no policy of the kind is among the
  documents, or the policy says nothing about the risk or its amount.
- No identified gap: the policy states what the clause asks for.

Every result cites the lines it rests on. None of them is advice or a
legal conclusion: the app compares lines of documents it was given. It
does not know a policy's general terms unless they were added, whether a
clause is valid, or whether a policy exists that was never uploaded.
The wording of every result says so ("the documents state", "was not
found"), and NOTES adds what each result does not mean.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import partial

from document_assistant.business_classifier import is_own
from document_assistant.business_profile import BusinessProfile
from document_assistant.contracts import (
    COVER,
    COVER_LABELS,
    DATE,
    EXCLUSION,
    GENERAL,
    LIMIT,
    PARTY,
    REQUIREMENT,
    RISK_LABELS,
    Contract,
    Stated,
    covers_match,
    own_parts,
)
from document_assistant.invoices import money

CONFIRMED_EXCLUSION = "confirmed_exclusion"
POTENTIAL_GAP = "potential_gap"
POSSIBLE_OVERLAP = "possible_overlap"
INSUFFICIENT = "insufficient_information"
NO_GAP = "no_identified_gap"
# In the order they are listed. In English; translated where they are shown.
STATUS_LABELS = {
    CONFIRMED_EXCLUSION: "Confirmed exclusion",
    POTENTIAL_GAP: "Potential gap",
    POSSIBLE_OVERLAP: "Possible overlap",
    INSUFFICIENT: "Insufficient information",
    NO_GAP: "No identified gap",
}
# What a result does not mean.
NOTES = {
    CONFIRMED_EXCLUSION: (
        "The exclusion is stated in the document cited. Whether it applies in a given case follows from "
        "the insurer's full terms, which this comparison does not judge."
    ),
    POTENTIAL_GAP: (
        "This compares amounts stated in two documents. It is not a finding that you are underinsured: "
        "ask the insurer or an insurance adviser."
    ),
    POSSIBLE_OVERLAP: (
        "Two policies of one kind can insure different things. Compare what each covers before you change "
        "or cancel anything."
    ),
    INSUFFICIENT: (
        "A document that is missing here does not mean that a policy is missing: the app only sees what "
        "was added to this workspace."
    ),
    NO_GAP: ("No gap was identified in what the documents state. This does not confirm that you are covered."),
}

REQUIRED = "Required by the contract: {cover}"
REQUIRED_AMOUNT = "Required by the contract: {cover}, at least {required}"
REQUIRED_RISKS = "Required by the contract: {cover}, including {risks}"
REQUIRED_AMOUNT_RISKS = "Required by the contract: {cover}, at least {required} for {risks}"
EXCLUDED = "A policy document states an exclusion that names: {risks}."
BELOW = "The policy states {stated}, which is less than the contract requires."
NO_POLICY = "No policy of this kind is among the documents of this workspace."
NOT_MENTIONED = "The policy documents of this workspace say nothing about: {risks}."
NO_AMOUNT = "The policy documents of this workspace state no amount to compare with."
MET = "The policy states {stated}. No exclusion that names this was found."
NAMED = "The policy names this as insured. No exclusion that names it was found."
EXISTS = "A policy of this kind is among the documents. The contract names no amount or risk to compare."
OVERLAP = "Two policies with different numbers are both: {cover}."
NOTICE_ALONE = (
    "This change notice refers to {reference}, but the policy or contract it changes is not among the "
    "documents of this workspace."
)
PARTY_UNSURE = "The app could not tell which party this clause obliges. Check whether it is you."
FINDING_MESSAGES = (
    REQUIRED,
    REQUIRED_AMOUNT,
    REQUIRED_RISKS,
    REQUIRED_AMOUNT_RISKS,
    EXCLUDED,
    BELOW,
    NO_POLICY,
    NOT_MENTIONED,
    NO_AMOUNT,
    MET,
    NAMED,
    EXISTS,
    OVERLAP,
    NOTICE_ALONE,
    PARTY_UNSURE,
)


@dataclass(frozen=True)
class Citation:
    """A line of a document a finding rests on."""

    document_id: str
    filename: str
    page: int | None
    quote: str


@dataclass(frozen=True)
class Finding:
    status: str
    # One of FINDING_MESSAGES: what the comparison found.
    outcome: str
    # The kind of insurance it is about, a key of COVER_LABELS.
    cover: str = ""
    risks: tuple[str, ...] = ()
    # Amounts as they are shown: "5.000.000,00 EUR".
    required: str = ""
    stated: str = ""
    reference: str = ""
    # Whether a clause of a contract is compared; an overlap or a lone notice has none.
    from_requirement: bool = False
    party_unsure: bool = False
    citations: tuple[Citation, ...] = ()
    # The keys of the contracts an overlap is between (Contract.key); empty for other findings.
    contracts: tuple[str, ...] = ()


Translate = Callable[..., str]


def _plain(text: str, **values: str) -> str:
    return text.format(**values)


def describe(finding: Finding, translate: Translate = _plain) -> list[str]:
    """The finding in sentences: what the contract requires, then what was found."""
    values = {
        "cover": translate(COVER_LABELS[finding.cover]) if finding.cover else "",
        "risks": ", ".join(translate(RISK_LABELS[risk]) for risk in finding.risks),
        "required": finding.required,
        "stated": finding.stated,
        "reference": finding.reference,
    }
    lines = []
    if finding.from_requirement:
        template = {
            (False, False): REQUIRED,
            (True, False): REQUIRED_AMOUNT,
            (False, True): REQUIRED_RISKS,
            (True, True): REQUIRED_AMOUNT_RISKS,
        }[bool(finding.required), bool(finding.risks)]
        lines.append(translate(template, **values))
    lines.append(translate(finding.outcome, **values))
    if finding.party_unsure:
        lines.append(translate(PARTY_UNSURE))
    return lines


def _cite(held: Stated) -> Citation:
    return Citation(held.source.document_id, held.source.filename, held.fact.page, held.fact.quote)


def _amount(held: Stated | None) -> Decimal | None:
    return Decimal(held.fact.value) if held and held.fact.kind == LIMIT and held.fact.value else None


def _main_limit(policy: Contract) -> Stated | None:
    """With no amount for all risks, the policy's own sum: the highest amount it states for a risk.

    "Personen- und Sachschäden: 3 Mio. EUR" beside "Vermögensschäden: 100.000 EUR": a minimum asked
    for the insurance as a whole is compared with the 3 million. Sub-limits of single risks are
    lower by design; a clause that names a risk is compared with that risk's own amount.
    """
    current = [policy.about(name) for name in dict.fromkeys(held.fact.name for held in policy.of(LIMIT))]
    limits = [(amount, held) for held in current if (amount := _amount(held)) is not None and held is not None]
    return max(limits, key=lambda limit: limit[0])[1] if limits else None


# The better result first: a clause is met if one policy meets it.
_FAVOURABLE = (NO_GAP, POTENTIAL_GAP, INSUFFICIENT, CONFIRMED_EXCLUSION)
_Result = tuple[str, str, str, tuple[Citation, ...]]


def _compare(policy: Contract, risk: str, required: Decimal | None) -> _Result:
    """(status, outcome, stated amount, citations) of one policy for one required risk, or for none."""
    general = policy.first(LIMIT, GENERAL)
    if not risk:
        if required is None:
            named = policy.first(COVER) or policy.number
            return NO_GAP, EXISTS, "", (_cite(named),) if named else ()
        return _against(general or _main_limit(policy), required)
    about = policy.about(risk)
    if about is None:
        return INSUFFICIENT, NOT_MENTIONED, "", ()
    if about.fact.kind == EXCLUSION:
        return CONFIRMED_EXCLUSION, EXCLUDED, "", (_cite(about),)
    if required is None:
        return NO_GAP, NAMED, "", (_cite(about),)
    # A risk named as insured without an amount of its own has the general one.
    return _against(about if about.fact.kind == LIMIT else general, required, also=about)


def _against(limit: Stated | None, required: Decimal, also: Stated | None = None) -> _Result:
    amount = _amount(limit)
    if limit is None or amount is None:
        return INSUFFICIENT, NO_AMOUNT, "", (_cite(also),) if also else ()
    cited = tuple(dict.fromkeys((_cite(limit), *((_cite(also),) if also else ()))))
    if amount >= required:
        return NO_GAP, MET, money(amount), cited
    return POTENTIAL_GAP, BELOW, money(amount), cited


def _own_roles(contract: Contract, profile: BusinessProfile | None) -> set[str]:
    return {
        held.fact.name
        for held in contract.of(PARTY)
        if any(is_own(part, profile) for part in own_parts(held.fact.value))
    }


def _requirement_findings(
    contract: Contract, policies: Sequence[Contract], profile: BusinessProfile | None
) -> list[Finding]:
    own = _own_roles(contract, profile)
    findings: list[Finding] = []
    for held in contract.of(REQUIREMENT):
        clause = held.fact
        if clause.party and own and clause.party not in own:
            # The clause obliges the other party: its insurance is not in this workspace.
            continue
        required = Decimal(clause.value) if clause.value else None
        matching = [policy for policy in policies if any(covers_match(clause.name, cover) for cover in policy.covers)]
        finding = partial(
            Finding,
            cover=clause.name,
            required=money(required) if required is not None else "",
            from_requirement=True,
            party_unsure=not (clause.party and own),
        )
        if not matching:
            findings.append(finding(INSUFFICIENT, NO_POLICY, risks=clause.risks, citations=(_cite(held),)))
            continue
        # Risks with the same result are one finding.
        grouped: dict[_Result, list[str]] = {}
        for risk in clause.risks or ("",):
            results = [_compare(policy, risk, required) for policy in matching]
            best = min(results, key=lambda result: _FAVOURABLE.index(result[0]))
            grouped.setdefault(best, []).append(risk)
        for (status, outcome, stated, cited), risks in grouped.items():
            findings.append(
                finding(
                    status,
                    outcome,
                    risks=tuple(risk for risk in risks if risk),
                    stated=stated,
                    citations=(_cite(held), *cited),
                )
            )
    return findings


def _periods_apart(first: Contract, second: Contract) -> bool:
    """Whether the documents state that one policy ended before the other began."""

    def period(contract: Contract) -> tuple[str, str]:
        start, end = contract.first(DATE, "start"), contract.first(DATE, "end")
        return (start.fact.value if start else "", end.fact.value if end else "")

    (first_start, first_end), (second_start, second_end) = period(first), period(second)
    return bool((first_end and second_start and first_end < second_start) or (
        second_end and first_start and second_end < first_start
    ))  # fmt: skip


def _overlap_findings(policies: Sequence[Contract]) -> list[Finding]:
    findings = []
    for index, first in enumerate(policies):
        for second in policies[index + 1 :]:
            shared = [cover for cover in first.covers if cover in second.covers]
            if not shared or _periods_apart(first, second):
                continue
            cited = [
                _cite(held)
                for policy in (first, second)
                if (held := policy.first(COVER, shared[0]) or policy.number or policy.first(PARTY))
            ]
            findings.append(
                Finding(
                    POSSIBLE_OVERLAP,
                    OVERLAP,
                    cover=shared[0],
                    citations=tuple(cited),
                    contracts=(first.key, second.key),
                )
            )
    return findings


def coverage_findings(contracts: Sequence[Contract], profile: BusinessProfile | None = None) -> list[Finding]:
    """What the comparison of the workspace's contracts and policies found, the gravest first."""
    policies = [contract for contract in contracts if contract.is_insurance]
    findings: list[Finding] = []
    for contract in contracts:
        if not contract.is_insurance:
            findings.extend(_requirement_findings(contract, policies, profile))
        number = contract.number
        if contract.only_notices and number:
            findings.append(
                Finding(INSUFFICIENT, NOTICE_ALONE, reference=number.fact.value, citations=(_cite(number),))
            )
    findings.extend(_overlap_findings(policies))
    order = list(STATUS_LABELS)
    return sorted(findings, key=lambda finding: order.index(finding.status))


def counts(findings: Sequence[Finding]) -> dict[str, int]:
    """How many findings have each result."""
    return {status: sum(1 for finding in findings if finding.status == status) for status in STATUS_LABELS}
