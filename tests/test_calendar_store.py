import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant.calendar_store import (
    NewCalendarEvent,
    add_calendar_events,
    calendar_ics,
    delete_calendar_event,
    list_calendar_events,
    set_calendar_event_done,
)


def _event(due_date: date, title: str = "Pay the back-payment") -> NewCalendarEvent:
    return NewCalendarEvent(
        document_id="doc",
        filename="strom.pdf",
        due_date=due_date,
        title=title,
        page=1,
        remind_days_before=7,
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
        added_again = add_calendar_events(
            [_event(date(2026, 11, 15))], self.database_path
        )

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
        self.assertEqual(
            list_calendar_events(self.database_path)[1].reminder_date, today
        )

        reminders = [
            event.title
            for event in list_calendar_events(self.database_path)
            if event.needs_reminder(today)
        ]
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


if __name__ == "__main__":
    unittest.main()
