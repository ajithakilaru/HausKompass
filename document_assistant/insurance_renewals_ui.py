"""The "Insurance to renew" list on the main page, each date with its letter."""

from datetime import date
from functools import partial

import streamlit as st

from document_assistant import database
from document_assistant.calendar_ui import when_due
from document_assistant.i18n import t
from document_assistant.insurance_renewals import Renewal, upcoming_renewals
from document_assistant.source_preview import (
    render_document_preview,
    source_label,
    source_link,
)


def _render_source(renewal: Renewal) -> None:
    render_document_preview(
        renewal.document_id,
        renewal.page,
        t(
            "The deadline “{deadline}” is on page {page}.",
            deadline=renewal.description,
            page=renewal.page,
        )
        if renewal.page
        else renewal.description,
        key=f"renewal_source_{renewal.document_id}_{renewal.due_date.isoformat()}",
    )


# Only dates less than this many days away are listed: those still leave
# time to act, and later ones would crowd the page.
RENEWAL_WINDOW_DAYS = 90


def render_insurance_renewals(today: date | None = None) -> None:
    """List the renewal dates due in under RENEWAL_WINDOW_DAYS; nothing without any."""
    today = today or date.today()
    try:
        renewals = [
            renewal
            for renewal in upcoming_renewals(today)
            if renewal.days_until(today) < RENEWAL_WINDOW_DAYS
        ]
    except database.Error as error:
        st.error(t("Could not load saved documents: {error}", error=error))
        return
    if not renewals:
        return
    with st.container(border=True):
        st.subheader(t("Insurance to renew"), anchor=False)
        st.caption(
            t(
                "From your saved insurance letters: the dates in the next "
                "{days} days by which a policy can be cancelled or renews. "
                "A date from an earlier year is moved to its next yearly "
                "date; check it against the letter.",
                days=RENEWAL_WINDOW_DAYS,
            )
        )
        for number, renewal in enumerate(renewals):
            moved = (
                " · :gray["
                + t("the letter shows {date}", date=f"{renewal.letter_shows:%d.%m.%Y}")
                + "]"
                if renewal.letter_shows
                else ""
            )
            name = f"{renewal.insurance_type}: " if renewal.insurance_type else ""
            st.markdown(
                f"**{renewal.due_date:%d.%m.%Y}** ({when_due(renewal.days_until(today))}) · "
                f"{name}{renewal.description}{moved}"
            )
            source_link(
                source_label(renewal.filename, renewal.page),
                f"renewal_{number}_{renewal.document_id}",
                partial(_render_source, renewal),
            )
