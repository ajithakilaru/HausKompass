"""Legal deadlines the app may calculate: few, versioned, and each checked against its source.

A legal deadline is calculated only from a rule listed here. A rule says
which text of which law it follows, when that text was read at its
official source, and from which date it applies. A date that falls
outside every version of a rule is not calculated at all: the app says
that it has no checked rule for it.

To change a rule, add a version; do not edit one that was released,
because events already stored name the version they were calculated with.

No deadline follows from what kind of business someone has. A rule
applies to a document that states what it is: a notice that names the
objection, with its date.
"""

from dataclasses import dataclass
from datetime import date, timedelta

from document_assistant.due_dates import add_to_date

OBJECTION = "ao-objection-period"


@dataclass(frozen=True)
class RuleVersion:
    rule_id: str
    version: str
    # How the rule is cited where it is shown.
    citation: str
    # Applies to notices posted on or after this day.
    applies_from: date
    # Days after posting on which a notice sent by post counts as received.
    days_until_received: int
    # The period that starts then, in months.
    months: int
    sources: tuple[str, ...]
    # The day the texts at the sources were read and compared.
    verified_on: date


RULES: dict[str, tuple[RuleVersion, ...]] = {
    OBJECTION: (
        RuleVersion(
            rule_id=OBJECTION,
            version="2025-01",
            citation="§ 355 Abs. 1, § 122 Abs. 2 Nr. 1, § 108 Abs. 3 AO",
            # Art. 97 § 1 Abs. 15 EGAO: for notices posted after 31 December 2024.
            applies_from=date(2025, 1, 1),
            days_until_received=4,
            months=1,
            sources=(
                "https://www.gesetze-im-internet.de/ao_1977/__355.html",
                "https://www.gesetze-im-internet.de/ao_1977/__122.html",
                "https://www.gesetze-im-internet.de/ao_1977/__108.html",
                "https://www.gesetze-im-internet.de/aoeg_1977/art_97__1.html",
            ),
            verified_on=date(2026, 12, 1),
        ),
    ),
}


def rule_for(rule_id: str, posted: date) -> RuleVersion | None:
    """The version of a rule that applies to a notice posted on that day; None if none was checked."""
    fitting = [version for version in RULES.get(rule_id, ()) if version.applies_from <= posted]
    return max(fitting, key=lambda version: version.applies_from, default=None)


def rule_version(rule_id: str, version: str) -> RuleVersion | None:
    return next((rule for rule in RULES.get(rule_id, ()) if rule.version == version), None)


def _easter(year: int) -> date:
    """Easter Sunday (Gregorian calendar; the anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    j, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * j - k - h + m + 32) % 7
    month = (h - m + r + 90) // 25
    day = (h - m + r + month + 19) % 32
    return date(year, month, day)


def nationwide_holidays(year: int) -> set[date]:
    """The public holidays every German state has. Those of single states are not known here."""
    easter = _easter(year)
    return {
        date(year, 1, 1),
        easter - timedelta(days=2),
        easter + timedelta(days=1),
        date(year, 5, 1),
        easter + timedelta(days=39),
        easter + timedelta(days=50),
        date(year, 10, 3),
        date(year, 12, 25),
        date(year, 12, 26),
    }


def next_working_day(day: date) -> date:
    """The day itself, or the next day that is no Saturday, Sunday, or nationwide holiday."""
    while day.weekday() >= 5 or day in nationwide_holidays(day.year):
        day += timedelta(days=1)
    return day


@dataclass(frozen=True)
class LegalDeadline:
    rule: RuleVersion
    # The day the notice counts as received.
    received: date
    due: date


def objection_deadline(posted: date) -> LegalDeadline | None:
    """The last day for an objection to a notice posted on that day; None without a checked rule.

    The notice counts as received on the fourth day after posting, the
    period is one month from then, and an end on a Saturday, Sunday, or
    holiday moves to the next working day. Holidays of single states are
    not considered, which can only make the date earlier than the law
    allows, never later.
    """
    rule = rule_for(OBJECTION, posted)
    if rule is None:
        return None
    received = posted + timedelta(days=rule.days_until_received)
    return LegalDeadline(rule, received, next_working_day(add_to_date(received, rule.months, "months")))
