"""A time the app saved, shown as the date and time of day where the user is.

Times are saved in UTC (the history of an invoice, of a deadline, of a
payment). When something was done is shown in the time zone of the user's
browser, which Streamlit reports (st.context.timezone): a payment marked
done at 22:15 in Berlin is shown at 22:15, also when the server runs in UTC.
Without a browser's time zone, as in the tests, the server's is used.
"""

from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st


def _browser_zone() -> tzinfo | None:
    try:
        name = st.context.timezone
    except (AttributeError, RuntimeError, KeyError):
        return None
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


def date_and_time(saved: str) -> tuple[str, str]:
    """The saved time (ISO, UTC) as "08.12.2026" and "22:15" in the user's time zone."""
    moment = datetime.fromisoformat(saved)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    local = moment.astimezone(_browser_zone())
    return f"{local:%d.%m.%Y}", f"{local:%H:%M}"
