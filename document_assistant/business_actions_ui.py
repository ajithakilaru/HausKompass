"""The Action center of a business workspace: what is to be done by when, and the reminders ahead.

Every event comes from a document of the workspace and shows the line it
was found in, how its date came about, and what is unsure about it
(business_event_detection.py). Nothing here asks the AI model anything,
and nothing is sent to anyone: reminders are shown in the app, and the
calendar file is downloaded by the person, after confirming it.
"""

from datetime import date, timedelta
from functools import partial

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_event_detection import sync_business_events
from document_assistant.business_events import (
    ACTION_KIND_LABELS,
    BASIS_LABELS,
    CHANGE_LABELS,
    COMPLETED,
    DISMISSED,
    PRIORITY_LABELS,
    REMINDER_OFFSET_OPTIONS,
    SNOOZED,
    STATUS_LABELS,
    TO_DO,
    TYPE_LABELS,
    BusinessEvent,
    EventError,
    as_calendar_events,
    complete_event,
    dismiss_event,
    event_history,
    list_events,
    reminder_timeline,
    reopen_event,
    reschedule_event,
    set_reminders,
    snooze_event,
)
from document_assistant.business_profile import load_profile
from document_assistant.business_rules import rule_version
from document_assistant.calendar_store import CalendarEvent, calendar_ics
from document_assistant.calendar_ui import when_due
from document_assistant.i18n import t
from document_assistant.source_preview import render_document_preview, source_link

NOTICE_KEY = "action_notice"
SNOOZE_DAYS = (1, 3, 7, 14)
# The entries of the timeline that are listed.
MOST_TIMELINE = 30
SOON_DAYS = 7


def event_title(event: BusinessEvent) -> str:
    """What an event is called: its type, in the user's language, and what it is about."""
    return f"{t(TYPE_LABELS[event.event_type])}: {event.subject}"


def load_events(today: date) -> list[BusinessEvent]:
    """The events of the open workspace, brought up to date with its documents first."""
    profile = load_profile()
    sync_business_events(profile.owner_name if profile else "", today)
    return list_events()


def calendar_entries(today: date) -> list[CalendarEvent]:
    """The events of the open workspace as entries of the calendar's month view."""
    return as_calendar_events(load_events(today), today, event_title)


def _act(action, event_id: int, *arguments) -> None:
    """Run one change of an event from a click and keep what went wrong for the next run."""
    try:
        action(event_id, *arguments)
    except EventError as error:
        st.session_state[NOTICE_KEY] = ("error", t(str(error)))
    except database.Error as error:
        log_error("business event", error)
        st.session_state[NOTICE_KEY] = ("error", str(error))


def _snooze(event_id: int, today: date) -> None:
    days = st.session_state.get(f"action_snooze_days_{event_id}", SNOOZE_DAYS[0])
    _act(snooze_event, event_id, today + timedelta(days=days), today)


def _reschedule(event_id: int) -> None:
    chosen = st.session_state.get(f"action_new_date_{event_id}")
    if chosen:
        _act(reschedule_event, event_id, chosen, st.session_state.get(f"action_note_{event_id}", "").strip())


def _save_reminders(event_id: int) -> None:
    state = st.session_state
    _act(set_reminders, event_id, state.get(f"action_offsets_{event_id}", []), state.get(f"action_who_{event_id}"))


def _show_source(event: BusinessEvent, key: str) -> None:
    render_document_preview(event.document_id, event.page, event.passage, key=key, highlights=[event.passage])


def _when(event: BusinessEvent, today: date) -> str:
    days = event.days_until(today)
    if event.due_date is None or days is None:
        return f"**{t('No date yet')}**"
    return f"**{event.due_date:%d.%m.%Y}** ({when_due(days)})"


def _render_facts(event: BusinessEvent, today: date) -> None:
    st.markdown(f"{_when(event, today)} · **{event_title(event)}**")
    kind, action = t(ACTION_KIND_LABELS[event.action_kind]), t(event.action)
    st.markdown(f"{kind}: {action}")
    facts = [
        t(BASIS_LABELS[event.date_basis]) if event.due_date else "",
        t(PRIORITY_LABELS[event.priority]),
        t("Confidence: {percent} %", percent=round(event.confidence * 100)),
        t(STATUS_LABELS[event.status_on(today)]),
    ]
    if event.status_on(today) == SNOOZED and event.snoozed_until:
        facts.append(t("until {date}", date=f"{event.snoozed_until:%d.%m.%Y}"))
    st.caption(" · ".join(fact for fact in facts if fact))
    if event.trigger_date:
        st.caption(t("Counted from {date}", date=f"{event.trigger_date:%d.%m.%Y}"))
    rule = rule_version(event.rule_id, event.rule_version) if event.rule_id else None
    if rule:
        st.caption(
            t(
                "Legal rule: {citation} (rule version {version}, compared with the law on {date})",
                citation=rule.citation,
                version=rule.version,
                date=f"{rule.verified_on:%d.%m.%Y}",
            )
        )
    for flag in event.flags:
        st.warning(t(flag), icon=":material/help:")
    if event.passage:
        text, source = st.columns([3, 2])
        text.caption(f"📄 {event.filename}: “{event.passage}”")
        if event.page:
            key = f"action_source_{event.event_id}"
            with source:
                source_link(
                    t("Source: page {page}", page=event.page), key, partial(_show_source, event, f"{key}_preview")
                )
    else:
        st.caption(f"📄 {event.filename}")


def _render_controls(event: BusinessEvent, today: date) -> None:
    identifier = event.event_id
    done, dismiss, days, snooze = st.columns([2, 2, 2, 2], vertical_alignment="bottom")
    done.button(t("Done"), key=f"action_done_{identifier}", on_click=_act, args=(complete_event, identifier))
    dismiss.button(
        t("Dismiss"),
        key=f"action_dismiss_{identifier}",
        on_click=_act,
        args=(dismiss_event, identifier),
        help=t("Not relevant for you. It stays in the list of closed events and is not found again."),
    )
    days.selectbox(
        t("Snooze for"),
        SNOOZE_DAYS,
        format_func=lambda count: t("{count} day(s)", count=count),
        key=f"action_snooze_days_{identifier}",
    )
    snooze.button(t("Snooze"), key=f"action_snooze_{identifier}", on_click=_snooze, args=(identifier, today))
    with st.expander(t("Reschedule, reminders, history")):
        new_date, note, save = st.columns([2, 3, 2], vertical_alignment="bottom")
        new_date.date_input(
            t("New due date"),
            value=event.due_date or today,
            format="DD.MM.YYYY",
            key=f"action_new_date_{identifier}",
        )
        note.text_input(t("Why (optional)"), key=f"action_note_{identifier}", max_chars=200)
        save.button(t("Reschedule"), key=f"action_reschedule_{identifier}", on_click=_reschedule, args=(identifier,))
        offsets, who, keep = st.columns([3, 2, 2], vertical_alignment="bottom")
        offsets.multiselect(
            t("Remind me"),
            REMINDER_OFFSET_OPTIONS,
            default=list(event.reminder_offsets),
            format_func=lambda count: t("{count} day(s) before", count=count),
            key=f"action_offsets_{identifier}",
        )
        who.text_input(t("Responsible"), value=event.responsible, key=f"action_who_{identifier}", max_chars=120)
        keep.button(t("Save"), key=f"action_reminders_{identifier}", on_click=_save_reminders, args=(identifier,))
        _render_history(event)


def _render_history(event: BusinessEvent) -> None:
    try:
        changes = event_history(event.event_id)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    for change in changes:
        old, new = (
            t(STATUS_LABELS.get(value, PRIORITY_LABELS.get(value, value))) if value else "—"
            for value in (change.old_value, change.new_value)
        )
        when = change.changed_at[:16].replace("T", " ")
        line = f"{when} UTC · {t(CHANGE_LABELS.get(change.change, change.change))}: {old} → **{new}**"
        # A note the app wrote is translated; a person's own note is shown as written.
        st.caption(line + (f" · {t(change.note)}" if change.note else ""))


def _render_event(event: BusinessEvent, today: date) -> None:
    with st.container(border=True):
        _render_facts(event, today)
        if event.status_on(today) in (COMPLETED, DISMISSED, SNOOZED):
            st.button(
                t("Reopen"), key=f"action_reopen_{event.event_id}", on_click=_act, args=(reopen_event, event.event_id)
            )
        else:
            _render_controls(event, today)


def render_action_summary(events: list[BusinessEvent], today: date) -> None:
    """How many events are overdue, due soon, unsure, and snoozed."""
    to_do = [event for event in events if event.status_on(today) == TO_DO]
    days = [(event, event.days_until(today)) for event in to_do]
    first, second, third, fourth = st.columns(4)
    first.metric(t("Overdue"), sum(1 for _, left in days if left is not None and left < 0))
    second.metric(
        t("Due within {count} days", count=SOON_DAYS),
        sum(1 for _, left in days if left is not None and 0 <= left <= SOON_DAYS),
    )
    third.metric(
        t("To check"),
        sum(1 for event in to_do if event.needs_attention(today)),
        help=t("Events without a date, or with a date the app is not sure about."),
    )
    fourth.metric(t("Snoozed"), sum(1 for event in events if event.status_on(today) == SNOOZED))


def _render_timeline(events: list[BusinessEvent], today: date) -> None:
    st.subheader(t("Reminder timeline"), anchor=False)
    entries = reminder_timeline(events, today)
    if not entries:
        st.caption(t("No reminders ahead."))
        return
    for entry in entries[:MOST_TIMELINE]:
        what = (
            t("Reminder, {count} day(s) before", count=entry.offset)
            if entry.offset
            else f"**{t('Due')}**"
        )
        st.markdown(f"**{entry.day:%d.%m.%Y}** · {what} · {event_title(entry.event)}")
    if len(entries) > MOST_TIMELINE:
        st.caption(t("{count} more later.", count=len(entries) - MOST_TIMELINE))


def _render_calendar_file(events: list[BusinessEvent], today: date) -> None:
    st.subheader(t("Reminders outside the app"), anchor=False)
    st.caption(
        t(
            "The app sends no e-mails or messages. To be reminded elsewhere, "
            "download a calendar file and import it into your own calendar. "
            "The file names your business partners and deadlines; where you "
            "import it, they are stored outside this app."
        )
    )
    confirmed = st.checkbox(
        t("I want these events in a calendar outside the app."), key="action_calendar_confirmed"
    )
    entries = [entry for entry in as_calendar_events(events, today, event_title) if not entry.done]
    st.download_button(
        t("Download calendar (.ics)"),
        data=calendar_ics(entries) if confirmed else "",
        file_name="hauskompass-business-deadlines.ics",
        mime="text/calendar",
        disabled=not confirmed or not entries,
        key="action_calendar_file",
    )


def render_action_center(today: date | None = None) -> None:
    today = today or date.today()
    st.title(t("Action center"))
    st.caption(
        t(
            "What your business documents ask you to do, and by when. Dates are "
            "found by rules in code, not by AI. Each event says whether its "
            "date is stated in the document or calculated, and what is unsure. "
            "Check the document before you rely on a date."
        )
    )
    try:
        events = load_events(today)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if NOTICE_KEY in st.session_state:
        kind, text = st.session_state.pop(NOTICE_KEY)
        getattr(st, kind)(text)
    if not events:
        st.info(
            t("No deadlines found yet. They appear here when you add documents on the Inbox page."),
            icon=":material/inbox:",
        )
        return
    render_action_summary(events, today)
    to_do = [event for event in events if event.status_on(today) == TO_DO]
    st.subheader(t("To do"), anchor=False)
    if not to_do:
        st.caption(t("Nothing to do right now."))
    for event in to_do:
        _render_event(event, today)
    _render_timeline(events, today)
    groups = (
        (SNOOZED, t("Snoozed ({count})")),
        (COMPLETED, t("Completed ({count})")),
        (DISMISSED, t("Dismissed ({count})")),
    )
    for status, label in groups:
        closed = [event for event in events if event.status_on(today) == status]
        if closed:
            with st.expander(label.format(count=len(closed))):
                for event in closed:
                    _render_event(event, today)
    _render_calendar_file(events, today)
