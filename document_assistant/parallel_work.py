"""Run pieces of work that do not depend on each other at the same time.

A page run waits for the AI model several times, for example for the
summary, the details, and the category of an upload. Each wait is a
network request during which the page run does nothing. Run together,
the user waits for the slowest of them instead of for all of them added up.

The work runs on other threads, so it must not call Streamlit: it takes
its input as arguments and hands back a value. What it did is shown, and
its errors are handled, by the page run afterwards.
"""

import contextvars
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

# Requests to the model at the same time; more would only meet its rate limit.
MAX_TOGETHER = 4


def run_together(
    tasks: Mapping[str, Callable[[], Any]],
) -> tuple[dict[str, Any], dict[str, Exception]]:
    """Run every task and wait for all of them.

    Returns what the tasks returned and what they raised, each by the
    task's name. One task failing does not stop the others. Every task
    sees the context of the caller (the account, the trace it belongs to).
    """
    if len(tasks) <= 1:
        # Nothing to gain from a thread.
        outcomes = {name: _attempt(task) for name, task in tasks.items()}
    else:
        with ThreadPoolExecutor(max_workers=min(len(tasks), MAX_TOGETHER)) as pool:
            # A context can be entered by one thread only, so each task
            # gets a copy, taken here on the caller's thread.
            futures = {
                name: pool.submit(contextvars.copy_context().run, _attempt, task)
                for name, task in tasks.items()
            }
            outcomes = {name: future.result() for name, future in futures.items()}
    results = {name: value for name, (value, error) in outcomes.items() if error is None}
    errors = {name: error for name, (_, error) in outcomes.items() if error is not None}
    return results, errors


def _attempt(task: Callable[[], Any]) -> tuple[Any, Exception | None]:
    try:
        return task(), None
    except Exception as error:  # noqa: BLE001
        return None, error
