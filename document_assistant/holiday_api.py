"""Public holidays from an external API, and the tool that checks a deadline.

A period that ends on a Saturday, Sunday, or public holiday ends on the
next working day (§ 193 BGB; § 108 (3) AO for tax notices). Public holidays
differ between the German federal states and from year to year, so the app
asks the Nager.Date API (https://date.nager.at) instead of keeping a list.

Only the year is sent: the request is
https://date.nager.at/api/v3/PublicHolidays/<year>/DE, with no date, no
state, and nothing about the user. The answer for a year is kept in memory,
so the API is asked once per year and server start.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from threading import Lock
from typing import cast

from langchain_core.tools import BaseTool, tool

API_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/DE"
# Seconds to wait for the API before the tool reports that it failed.
API_TIMEOUT_SECONDS = 8
# Years around today the tool answers for; deadlines of letters lie in them.
YEARS_BACK = 1
YEARS_AHEAD = 3
# A run of days off is never longer than a few days.
_MAX_DAYS_OFF = 14

# The federal states by the code the API uses after "DE-".
STATES = {
    "BW": "Baden-Württemberg",
    "BY": "Bayern",
    "BE": "Berlin",
    "BB": "Brandenburg",
    "HB": "Bremen",
    "HH": "Hamburg",
    "HE": "Hessen",
    "MV": "Mecklenburg-Vorpommern",
    "NI": "Niedersachsen",
    "NW": "Nordrhein-Westfalen",
    "RP": "Rheinland-Pfalz",
    "SL": "Saarland",
    "SN": "Sachsen",
    "ST": "Sachsen-Anhalt",
    "SH": "Schleswig-Holstein",
    "TH": "Thüringen",
}
# Names users and models write instead of the German ones.
_STATE_ALIASES = {
    "bavaria": "BY",
    "hesse": "HE",
    "lower saxony": "NI",
    "north rhine-westphalia": "NW",
    "nrw": "NW",
    "rhineland-palatinate": "RP",
    "saxony": "SN",
    "saxony-anhalt": "ST",
    "thuringia": "TH",
    "mecklenburg-western pomerania": "MV",
    "baden-wuerttemberg": "BW",
    "thueringen": "TH",
}
RULE = (
    "If a period for a declaration or a payment ends on a Saturday, Sunday, "
    "or public holiday, it ends on the next working day (§ 193 BGB; § 108 (3) "
    "AO for tax notices). General information, not legal advice."
)


class HolidayLookupError(ValueError):
    """The holidays could not be looked up; the message says why."""


@dataclass(frozen=True)
class Holiday:
    day: date
    # The German name, as on a calendar, and the English one.
    local_name: str
    name: str
    # The codes of the states it applies in; None for all of Germany.
    states: frozenset[str] | None

    def applies_in(self, state: str | None) -> bool:
        return self.states is None or (state is not None and state in self.states)


# Fetches the holidays of one year; replaced in tests.
HolidayFetcher = Callable[[int], list[Holiday]]


def parse_holidays(payload: object) -> list[Holiday]:
    """The API's answer as holidays; HolidayLookupError if it has another shape."""
    try:
        return [
            Holiday(
                day=date.fromisoformat(item["date"]),
                local_name=str(item["localName"]),
                name=str(item["name"]),
                states=None
                if item.get("global") or not item.get("counties")
                else frozenset(code.removeprefix("DE-") for code in item["counties"]),
            )
            # Any other shape fails below, as TypeError, KeyError, or the like.
            for item in cast(list[dict], payload)
            if "Public" in (item.get("types") or ["Public"])
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise HolidayLookupError(
            "The public-holiday service sent an answer that could not be read."
        ) from error


def fetch_holidays(year: int) -> list[Holiday]:
    """Ask the API for the public holidays of a year in Germany."""
    request = urllib.request.Request(
        API_URL.format(year=year),
        headers={"Accept": "application/json", "User-Agent": "document-assistant"},
    )
    try:
        with urllib.request.urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise HolidayLookupError(
            "The public-holiday service could not be reached. Say that you "
            "could not check for public holidays, and give the date with "
            "that warning."
        ) from error
    return parse_holidays(payload)


_cache: dict[int, list[Holiday]] = {}
_cache_lock = Lock()


def holidays_of(year: int, fetch: HolidayFetcher = fetch_holidays) -> list[Holiday]:
    """The holidays of a year, asked for once."""
    with _cache_lock:
        if fetch is fetch_holidays and year in _cache:
            return _cache[year]
    holidays = fetch(year)
    if fetch is fetch_holidays:
        with _cache_lock:
            _cache[year] = holidays
    return holidays


def state_code(state: str) -> str | None:
    """The code of a federal state given by code or name; None for none given."""
    wanted = " ".join(state.split()).casefold().removeprefix("de-")
    if not wanted:
        return None
    for code, name in STATES.items():
        if wanted in (code.casefold(), name.casefold()):
            return code
    if wanted in _STATE_ALIASES:
        return _STATE_ALIASES[wanted]
    raise ValueError(
        f"{state!r} is not a German federal state. Use a code such as BW, BY, "
        "or NW, or leave state empty."
    )


def working_day_report(
    day: date, state: str | None, fetch: HolidayFetcher = fetch_holidays
) -> dict:
    """Whether day is a working day, and the next one if it is not.

    Without a state only nationwide holidays are certain; a holiday of
    some states is reported with the states it applies in.
    """

    def holidays_on(a_day: date) -> list[Holiday]:
        return [holiday for holiday in holidays_of(a_day.year, fetch) if holiday.day == a_day]

    def is_off(a_day: date) -> bool:
        return a_day.weekday() >= 5 or any(
            holiday.applies_in(state) for holiday in holidays_on(a_day)
        )

    found = holidays_on(day)
    here = [holiday for holiday in found if holiday.applies_in(state)]
    elsewhere = [holiday for holiday in found if not holiday.applies_in(state)]
    report: dict = {
        "date": day.isoformat(),
        "weekday": day.strftime("%A"),
        "federal_state": STATES[state] if state else "not given",
    }
    if here:
        report["public_holiday"] = f"{here[0].local_name} ({here[0].name})"
    if elsewhere:
        # Matters when the state is unknown or the recipient sits elsewhere.
        report["public_holiday_only_in"] = {
            f"{holiday.local_name} ({holiday.name})": sorted(
                STATES.get(code, code) for code in holiday.states or ()
            )
            for holiday in elsewhere
        }
    report["is_working_day"] = (
        "depends on the federal state"
        if elsewhere and state is None and not is_off(day)
        else not is_off(day)
    )
    if is_off(day):
        next_day = day
        for _ in range(_MAX_DAYS_OFF):
            next_day += timedelta(days=1)
            if not is_off(next_day):
                break
        report["next_working_day"] = next_day.isoformat()
        report["next_working_day_weekday"] = next_day.strftime("%A")
        report["rule"] = RULE
    elif elsewhere and state is None:
        report["note"] = (
            "This is a public holiday in some federal states only. Ask the "
            "user which state they live in, or name the states."
        )
    report["source"] = "Public holidays from date.nager.at"
    return report


def build_working_day_tool(today: date, fetch: HolidayFetcher = fetch_holidays) -> BaseTool:
    @tool
    def check_working_day(day: str, state: str = "") -> str:
        """Check whether a date is a working day in Germany, using a public
        holiday calendar from the internet.

        Use this when a deadline or payment date falls on a Saturday or
        Sunday or may be a public holiday, or when the user asks about
        public holidays or whether a deadline moves. Returns the weekday,
        the public holiday if there is one, and the next working day, to
        which a deadline moves by law.

        Args:
            day: The date to check, YYYY-MM-DD.
            state: The German federal state the user lives in, as a code
                (BW, BY, BE, BB, HB, HH, HE, MV, NI, NW, RP, SL, SN, ST, SH,
                TH) or name. Leave empty if you do not know it; then only
                nationwide holidays are certain.
        """
        checked = date.fromisoformat(day)
        if not today.year - YEARS_BACK <= checked.year <= today.year + YEARS_AHEAD:
            raise ValueError(
                f"Public holidays are only known from {today.year - YEARS_BACK} "
                f"to {today.year + YEARS_AHEAD}."
            )
        return json.dumps(
            working_day_report(checked, state_code(state), fetch), ensure_ascii=False
        )

    return check_working_day
