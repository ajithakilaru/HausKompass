import calendar
import html
from datetime import date, timedelta

import streamlit as st

from document_assistant import database
from document_assistant.calendar_store import (
    DEFAULT_REMINDER_DAYS,
    MONTHLY,
    ONCE,
    REMINDER_DAY_OPTIONS,
    REPEAT_OPTIONS,
    WEEKLY,
    CalendarEvent,
    NewCalendarEvent,
    add_calendar_events,
    calendar_ics,
    delete_calendar_event,
    list_calendar_events,
    set_calendar_event_done,
    set_repetition_done,
)
from document_assistant.document_extraction import (
    CALCULATED_DATE_NOTE,
    DocumentExtraction,
)
from document_assistant.i18n import t
from document_assistant.shown_time import date_and_time
from document_assistant.source_preview import (
    render_document_preview,
    source_label,
    source_link,
)

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# The top of the calendar page lists what is due in fewer days than this.
DUE_SOON_DAYS = 30


def repeat_label(repeats: str) -> str:
    return {ONCE: t("Once"), WEEKLY: t("Weekly"), MONTHLY: t("Monthly")}[repeats]


def _source(event: CalendarEvent) -> str:
    """The document a deadline comes from, with its page if known."""
    return source_label(event.filename, event.page)


def when_due(days: int) -> str:
    if days < 0:
        return t("{count} day(s) overdue", count=-days)
    if days == 0:
        return t("due today")
    return t("due tomorrow") if days == 1 else t("due in {count} days", count=days)


def render_deadline_reminders(include_upcoming: bool = True) -> None:
    """Show open deadlines that are overdue or inside their reminder window.

    Without include_upcoming only the overdue ones are shown.
    """
    today = date.today()
    try:
        events = [
            event for event in list_calendar_events() if event.needs_reminder(today)
        ]
    except database.Error as error:
        st.error(t("Could not load your calendar reminders: {error}", error=error))
        return
    overdue = [event for event in events if event.days_until(today) < 0]
    upcoming = [event for event in events if event.days_until(today) >= 0] if include_upcoming else []
    for events_group, show in ((overdue, st.error), (upcoming, st.warning)):
        if events_group:
            show(
                f"**{t('Deadline reminder')}**\n\n"
                + "\n".join(
                    f"- **{event.due_date:%d.%m.%Y}** ({when_due(event.days_until(today))}): "
                    f"{event.title} · 📄 {_source(event)}"
                    for event in events_group
                ),
                icon="⏰",
            )


def _render_due_soon(events: list[CalendarEvent], today: date, overdue: list[CalendarEvent] | None = None) -> None:
    """Every open date in the next DUE_SOON_DAYS days, each date of a repeating deadline too.

    overdue are open deadlines whose day has passed, listed above them: the
    Action center's, which the reminders at the top of the page do not show.
    """
    last_day = today + timedelta(days=DUE_SOON_DAYS - 1)
    due = sorted(
        (
            (day, event)
            for event in events
            if not event.done
            for day in event.dates_between(today, last_day)
            if not event.done_through or day > event.done_through
        ),
        key=lambda entry: (entry[0], entry[1].title),
    )
    with st.container(border=True):
        if overdue:
            st.subheader(t("Overdue"), anchor=False)
            st.markdown(
                "\n".join(
                    f"- **{event.due_date:%d.%m.%Y}** ({when_due(event.days_until(today))}): {event.title}"
                    f" · 📄 {_source(event)}"
                    for event in sorted(overdue, key=lambda event: (event.due_date, event.title))
                )
            )
        st.subheader(t("Due in the next 30 days"), anchor=False)
        if not due:
            st.caption(t("Nothing is due in the next 30 days."))
            return
        st.markdown(
            "\n".join(
                f"- **{day:%d.%m.%Y}** ({when_due((day - today).days)}): {event.title}"
                + (f" · 🔁 {repeat_label(event.repeats)}" if event.repeats else "")
                + f" · 📄 {_source(event)}"
                for day, event in due
            )
        )


def _render_upcoming_reminders(events: list[CalendarEvent], today: date) -> None:
    """List later open deadlines whose reminder has not started yet, by reminder date.

    Those due in the next DUE_SOON_DAYS days are listed above the calendar instead.
    """
    upcoming = sorted(
        (
            event
            for event in events
            if not event.done
            and not event.needs_reminder(today)
            and event.days_until(today) >= DUE_SOON_DAYS
        ),
        key=lambda event: (event.reminder_date, event.event_id),
    )
    if upcoming:
        st.info(
            f"**{t('Upcoming reminders')}**\n\n"
            + "\n".join(
                f"- **{event.reminder_date:%d.%m.%Y}**: {event.title} · "
                f"📄 {_source(event)} ("
                + t("deadline {date}", date=f"{event.due_date:%d.%m.%Y}")
                + f", {when_due(event.days_until(today))})"
                for event in upcoming
            ),
            icon="🔔",
        )


def render_calendar_confirmation(
    extraction: DocumentExtraction, document_id: str, filename: str
) -> None:
    """Let the user choose which extracted due dates go into the calendar."""
    st.subheader(t("Add deadlines to your calendar"))
    if not extraction.due_dates:
        st.caption(t("This document has no due dates to add."))
        return
    try:
        existing = list_calendar_events(document_id=document_id)
    except database.Error as error:
        st.error(t("Could not load your calendar: {error}", error=error))
        return
    existing_titles = {event.title for event in existing}
    existing_dates = {(event.first_date or event.due_date).isoformat() for event in existing}

    st.caption(
        t(
            "Nothing is added until you confirm. Check the dates first; dates "
            "the AI calculated are not ticked."
        )
    )
    with st.form(f"calendar_form_{document_id}"):
        choices = []
        for number, due in enumerate(sorted(extraction.due_dates, key=lambda due: due.date)):
            title = due.description.removesuffix(CALCULATED_DATE_NOTE)
            try:
                due_date = date.fromisoformat(due.date)
            except ValueError:
                st.markdown(
                    f"- {due.date}: {due.description} ({t('not a valid date')})"
                )
                continue
            if title in existing_titles or due.date in existing_dates:
                st.markdown(
                    f"✅ **{due_date:%d.%m.%Y}** {title} · {t('in your calendar')}"
                )
                continue
            calculated = due.description.endswith(CALCULATED_DATE_NOTE)
            add_column, date_column, repeat_column, text_column = st.columns([1, 2, 2, 4])
            add = add_column.checkbox(
                t("Add"), value=not calculated, key=f"calendar_add_{document_id}_{number}"
            )
            chosen_date = date_column.date_input(
                t("Date"),
                value=due_date,
                format="DD.MM.YYYY",
                key=f"calendar_date_{document_id}_{number}",
                label_visibility="collapsed",
            )
            repeats = repeat_column.selectbox(
                t("Repeat"),
                REPEAT_OPTIONS,
                format_func=repeat_label,
                key=f"calendar_repeat_{document_id}_{number}",
                label_visibility="collapsed",
                help=t(
                    "Choose Weekly or Monthly for a payment that repeats, such "
                    "as a monthly instalment: the calendar then shows every date."
                ),
            )
            text_column.markdown(
                f"{title} · {t('page {page}', page=due.page)}"
                + (
                    f"  \n:orange[{t('Calculated by the AI — check this date.')}]"
                    if calculated
                    else ""
                )
            )
            choices.append((add, chosen_date, repeats, title, due.page))

        remind_days = st.selectbox(
            t("Remind me"),
            REMINDER_DAY_OPTIONS,
            index=REMINDER_DAY_OPTIONS.index(DEFAULT_REMINDER_DAYS),
            format_func=lambda days: t("{count} day(s) before", count=days),
            key=f"calendar_remind_{document_id}",
        )
        submitted = st.form_submit_button(
            t("Add selected deadlines to calendar"), disabled=not choices
        )

    if submitted:
        events = [
            NewCalendarEvent(
                document_id=document_id,
                filename=filename,
                due_date=chosen_date,
                title=title,
                page=page,
                remind_days_before=remind_days,
                repeats=repeats,
            )
            for add, chosen_date, repeats, title, page in choices
            if add
        ]
        if not events:
            st.warning(t("Tick at least one deadline to add."))
            return
        try:
            added = add_calendar_events(events)
        except database.Error as error:
            st.error(t("Could not update your calendar: {error}", error=error))
            return
        st.toast(t("Added {count} deadline(s) to your calendar.", count=added), icon="📅")
        st.rerun()


def _month_grid(year: int, month: int, events: list[CalendarEvent]) -> str:
    today = date.today()
    weeks = calendar.Calendar().monthdatescalendar(year, month)
    # (event, whether that date is done) for each day of the grid.
    by_day: dict[date, list[tuple[CalendarEvent, bool]]] = {}
    # Open deadlines also appear on the day their reminder starts.
    reminders_by_day: dict[date, list[CalendarEvent]] = {}
    for event in events:
        for day in event.dates_between(weeks[0][0], weeks[-1][-1]):
            done = event.done or bool(event.done_through and day <= event.done_through)
            by_day.setdefault(day, []).append((event, done))
        if not event.done:
            reminders_by_day.setdefault(event.reminder_date, []).append(event)
    reminder_label = t("Deadline reminder")

    def item(event: CalendarEvent, classes: str, tooltip: str, prefix: str = "") -> str:
        # Only the description; the list below the grid names the document.
        return (
            f'<div class="{classes}" title="{html.escape(tooltip)}">'
            f"{prefix}{html.escape(event.title)}</div>"
        )

    header = "".join(f"<th>{html.escape(t(name))}</th>" for name in WEEKDAY_NAMES)
    rows = []
    for week in weeks:
        cells = []
        for day in week:
            classes = []
            if day.month != month:
                classes.append("outside")
            if day == today:
                classes.append("today")
            items = "".join(
                item(event, "event done" if done else "event", event.title)
                for event, done in by_day.get(day, [])
            ) + "".join(
                item(
                    event,
                    "event reminder",
                    f"{reminder_label}: {event.due_date:%d.%m.%Y} · {event.title}",
                    prefix="⏰ ",
                )
                for event in reminders_by_day.get(day, [])
            )
            cells.append(
                f'<td class="{" ".join(classes)}"><div class="day">{day.day}</div>{items}</td>'
            )
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        "<style>"
        ".cal{width:100%;border-collapse:collapse;table-layout:fixed;font-size:0.8rem}"
        ".cal th{padding:4px;text-align:left;opacity:.7;font-weight:600}"
        ".cal td{vertical-align:top;height:84px;padding:4px;"
        "border:1px solid rgba(128,128,128,.3)}"
        ".cal td.outside{opacity:.4}"
        ".cal td.today .day{font-weight:700;color:#e8590c}"
        ".cal .event{margin-top:3px;padding:2px 4px;border-radius:4px;"
        "background:rgba(232,89,12,.15);overflow:hidden;text-overflow:ellipsis;"
        "white-space:nowrap}"
        ".cal .event.reminder{background:rgba(25,113,194,.15)}"
        ".cal .event.done{text-decoration:line-through;opacity:.6}"
        "</style>"
        f'<table class="cal"><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _shift_month(months: int) -> None:
    year, month = st.session_state.calendar_month
    month_index = year * 12 + month - 1 + months
    st.session_state.calendar_month = (month_index // 12, month_index % 12 + 1)


def _render_source_document(event: CalendarEvent) -> None:
    """The saved letter a deadline comes from, page by page."""
    render_document_preview(
        event.document_id,
        event.page,
        t("The deadline “{deadline}” is on page {page}.", deadline=event.title, page=event.page)
        if event.page
        else event.title,
        key=f"source_{event.event_id}",
    )


def done_text(event: CalendarEvent) -> str:
    """That a deadline is done, and when it was marked done where that is known."""
    if not event.done_at:
        return t("done")
    day, time = date_and_time(event.done_at)
    return t("done on {date} at {time}", date=day, time=time)


def _render_event_row(event: CalendarEvent, today: date) -> None:
    date_column, text_column, done_column, delete_column = st.columns([2, 6, 2, 2])
    date_column.markdown(f"**{event.due_date:%d.%m.%Y}**")
    status = done_text(event) if event.done else when_due(event.days_until(today))
    if event.repeats:
        status += f" · 🔁 {repeat_label(event.repeats)}"
        if event.done_at:
            day, time = date_and_time(event.done_at)
            status += " · " + t("last marked done on {date} at {time}", date=day, time=time)
    with text_column:
        st.markdown(event.title)
        source_link(
            _source(event),
            f"event_source_{event.event_id}",
            lambda: _render_source_document(event),
        )
        st.markdown(
            f":gray[{status} · "
            + t("reminder {count} day(s) before", count=event.remind_days_before)
            + "]"
        )
    if event.repeats:
        # Marks this date done; the deadline moves on to its next date.
        done_column.button(
            t("Done"),
            key=f"event_done_{event.event_id}",
            on_click=set_repetition_done,
            args=(event.event_id, event.due_date),
        )
    else:
        done_column.button(
            t("Reopen") if event.done else t("Done"),
            key=f"event_done_{event.event_id}",
            on_click=set_calendar_event_done,
            args=(event.event_id, not event.done),
        )
    delete_column.button(
        t("Remove"),
        key=f"event_delete_{event.event_id}",
        on_click=delete_calendar_event,
        args=(event.event_id,),
    )


def render_calendar_page(extra_events: list[CalendarEvent] | None = None) -> None:
    """The calendar; extra_events are shown in the month view and managed elsewhere."""
    st.title(t("Deadline calendar"))
    render_deadline_reminders(include_upcoming=False)
    today = date.today()
    try:
        events = list_calendar_events(today=today)
    except database.Error as error:
        st.error(t("Could not load your calendar: {error}", error=error))
        return
    if events or extra_events:
        overdue = [event for event in extra_events or [] if not event.done and event.days_until(today) < 0]
        _render_due_soon([*events, *(extra_events or [])], today, overdue)
    _render_upcoming_reminders(events, today)

    st.session_state.setdefault("calendar_month", (today.year, today.month))
    year, month = st.session_state.calendar_month
    previous_column, title_column, next_column = st.columns([1, 4, 1])
    previous_column.button("◀", key="calendar_previous", on_click=_shift_month, args=(-1,))
    title_column.markdown(
        f"<h3 style='text-align:center;margin:0'>"
        f"{html.escape(t(MONTH_NAMES[month - 1]))} {year}</h3>",
        unsafe_allow_html=True,
    )
    next_column.button("▶", key="calendar_next", on_click=_shift_month, args=(1,))
    st.html(_month_grid(year, month, [*events, *(extra_events or [])]))
    if extra_events:
        st.caption(
            t(
                "The month view also shows the deadlines of the Action center. "
                "Complete, snooze, or reschedule them there."
            )
        )

    if not events:
        # The Action center's deadlines are in the month view: it is not empty then.
        if not extra_events:
            st.info(
                t(
                    "Your calendar is empty. Upload a document and confirm its "
                    "deadlines under “Add deadlines to your calendar”."
                )
            )
        return

    open_events = [event for event in events if not event.done]
    st.subheader(t("Open deadlines"))
    for event in open_events:
        _render_event_row(event, today)
    if not open_events:
        st.caption(t("No open deadlines."))
    if done_events := [event for event in events if event.done]:
        with st.expander(t("Done ({count})", count=len(done_events))):
            for event in done_events:
                _render_event_row(event, today)

    st.download_button(
        t("Download calendar (.ics)"),
        data=calendar_ics(events),
        file_name="hauskompass-deadlines.ics",
        mime="text/calendar",
        disabled=not open_events,
    )
    st.caption(
        t(
            "Import the file into your phone or computer calendar. Some "
            "calendars, such as Google Calendar and Outlook, ignore the "
            "reminders in imported files; set a notification there yourself."
        )
    )
