import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant import database
from document_assistant.calendar_store import (
    MONTHLY,
    ONCE,
    WEEKLY,
    NewCalendarEvent,
    add_calendar_events,
    add_months,
    calendar_ics,
    delete_calendar_event,
    list_calendar_events,
    set_calendar_event_done,
    set_repetition_done,
)
from document_assistant.document_store import SCHEMA_VERSION
from document_assistant.schema_rollback import ROLLBACKS, _drop_calendar_repeats, rollback_database, schema_version

# The version before the one that added repeating deadlines.
BEFORE_REPEATS = next(version for version, step in ROLLBACKS.items() if step is _drop_calendar_repeats) - 1


def _event(due_date: date, title: str = "Pay the back-payment", repeats: str = ONCE) -> NewCalendarEvent:
    return NewCalendarEvent(
        document_id="doc",
        filename="strom.pdf",
        due_date=due_date,
        title=title,
        page=1,
        remind_days_before=7,
        repeats=repeats,
    )


class CalendarStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_events_are_listed_by_date_and_duplicates_ignored(self) -> None:
        added = add_calendar_events(
            [_event(date(2026, 12, 1)), _event(date(2026, 11, 15))],
            self.database_path,
        )
        added_again = add_calendar_events([_event(date(2026, 11, 15))], self.database_path)

        events = list_calendar_events(self.database_path)
        self.assertEqual((added, added_again), (2, 0))
        self.assertEqual(
            [event.due_date for event in events],
            [date(2026, 11, 15), date(2026, 12, 1)],
        )

    def test_events_can_be_marked_done_and_removed(self) -> None:
        add_calendar_events([_event(date(2026, 11, 15))], self.database_path)
        event_id = list_calendar_events(self.database_path)[0].event_id

        set_calendar_event_done(event_id, True, self.database_path)
        self.assertTrue(list_calendar_events(self.database_path)[0].done)

        delete_calendar_event(event_id, self.database_path)
        self.assertEqual(list_calendar_events(self.database_path), [])

    def test_reminders_cover_the_window_and_overdue_events(self) -> None:
        add_calendar_events(
            [
                _event(date(2026, 11, 4), "Inside the window"),
                _event(date(2026, 11, 5), "Outside the window"),
                _event(date(2026, 10, 20), "Overdue"),
            ],
            self.database_path,
        )
        today = date(2026, 10, 28)
        self.assertEqual(list_calendar_events(self.database_path)[1].reminder_date, today)

        reminders = [event.title for event in list_calendar_events(self.database_path) if event.needs_reminder(today)]
        self.assertEqual(reminders, ["Overdue", "Inside the window"])

    def test_ics_export_has_an_alarm_and_skips_done_events(self) -> None:
        add_calendar_events(
            [_event(date(2026, 11, 15)), _event(date(2026, 12, 1), "Old; done")],
            self.database_path,
        )
        done_event = list_calendar_events(self.database_path)[1]
        set_calendar_event_done(done_event.event_id, True, self.database_path)

        ics = calendar_ics(list_calendar_events(self.database_path))

        self.assertIn("DTSTART;VALUE=DATE:20261115", ics)
        # Seven days before, at 09:00.
        self.assertIn("TRIGGER:-P6DT15H", ics)
        self.assertNotIn("Old", ics)
        self.assertEqual(ics.count("BEGIN:VEVENT"), 1)


class RepeatingDeadlineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def test_a_month_without_the_day_takes_its_last_day(self) -> None:
        self.assertEqual(add_months(date(2027, 1, 31), 1), date(2027, 2, 28))
        self.assertEqual(add_months(date(2027, 1, 31), 2), date(2027, 3, 31))
        self.assertEqual(add_months(date(2027, 11, 30), 3), date(2028, 2, 29))

    def test_a_repeating_deadline_shows_its_next_date_from_today(self) -> None:
        add_calendar_events(
            [
                _event(date(2026, 10, 31), "Kita fee", MONTHLY),
                _event(date(2026, 11, 2), "Lunch money", WEEKLY),
                _event(date(2026, 11, 20), "Once, overdue"),
            ],
            self.database_path,
        )

        events = list_calendar_events(self.database_path, today=date(2026, 11, 24))

        self.assertEqual(
            [(event.title, event.due_date) for event in events],
            [
                ("Once, overdue", date(2026, 11, 20)),
                # The last day of November, and the Monday after 23 November.
                ("Kita fee", date(2026, 11, 30)),
                ("Lunch money", date(2026, 11, 30)),
            ],
        )
        kita = events[1]
        self.assertEqual(kita.first_date, date(2026, 10, 31))
        self.assertEqual(
            list(kita.dates_between(date(2026, 10, 1), date(2027, 3, 1))),
            [date(2026, 10, 31), date(2026, 11, 30), date(2026, 12, 31), date(2027, 1, 31), date(2027, 2, 28)],
        )
        self.assertEqual(list(events[0].dates_between(date(2026, 11, 1), date(2026, 11, 30))), [date(2026, 11, 20)])

    def test_marking_a_date_done_moves_to_the_next_one(self) -> None:
        add_calendar_events([_event(date(2026, 10, 31), "Kita fee", MONTHLY)], self.database_path)
        today = date(2026, 11, 24)
        kita = list_calendar_events(self.database_path, today=today)[0]

        set_repetition_done(kita.event_id, kita.due_date, self.database_path)
        kita = list_calendar_events(self.database_path, today=today)[0]

        self.assertEqual((kita.due_date, kita.done_through, kita.done), (date(2026, 12, 31), date(2026, 11, 30), False))
        self.assertFalse(kita.needs_reminder(today))

    def test_the_calendar_file_repeats_the_deadline(self) -> None:
        add_calendar_events(
            [
                _event(date(2026, 10, 31), "Kita fee", MONTHLY),
                _event(date(2026, 11, 15), "Rent", MONTHLY),
                _event(date(2026, 11, 2), "Lunch money", WEEKLY),
            ],
            self.database_path,
        )

        ics = calendar_ics(list_calendar_events(self.database_path, today=date(2026, 11, 24)))

        self.assertIn("DTSTART;VALUE=DATE:20261130\r\nSUMMARY:Kita fee", ics)
        self.assertIn("RRULE:FREQ=MONTHLY;BYMONTHDAY=28,29,30,31;BYSETPOS=-1", ics)
        self.assertIn("DTSTART;VALUE=DATE:20261215\r\nSUMMARY:Rent", ics)
        self.assertIn("RRULE:FREQ=MONTHLY;BYMONTHDAY=15", ics)
        self.assertIn("RRULE:FREQ=WEEKLY", ics)

    def test_going_back_is_refused_while_a_deadline_repeats(self) -> None:
        add_calendar_events(
            [_event(date(2026, 11, 15)), _event(date(2026, 10, 31), "Kita fee", MONTHLY)], self.database_path
        )

        with self.assertRaises(database.Error):
            rollback_database(self.database_path, BEFORE_REPEATS)
        self.assertEqual(schema_version(self.database_path), SCHEMA_VERSION)

        delete_calendar_event(list_calendar_events(self.database_path)[-1].event_id, self.database_path)
        self.assertEqual(rollback_database(self.database_path, BEFORE_REPEATS), SCHEMA_VERSION)
        self.assertEqual(schema_version(self.database_path), BEFORE_REPEATS)
        # Back on the newer app, the step runs again and the deadline is kept.
        self.assertEqual([event.title for event in list_calendar_events(self.database_path)], ["Pay the back-payment"])
        self.assertEqual(schema_version(self.database_path), SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
