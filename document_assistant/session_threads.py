"""The browser session on the threads that run the steps of the chat's graph.

While an answer streams (answer_drafts.py), LangGraph runs each step of the
graph on a worker thread, so that the main thread can pass on the words as
the model writes them. Streamlit keeps a session on its own thread: on a
worker, there is no signed-in account, no open workspace, and no session
state, and the search of the saved documents failed with NotSignedInError.

The chat page sets how a step takes the session along (carry_session); each
step of the graph is wrapped (in_caller_session) and runs within it. Context
variables reach the workers, as LangGraph copies them; Streamlit's session
does not, so it is attached to the worker for the step and taken off again.
Without a caller's setup, as in the tests and the evaluation, nothing changes.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial, wraps
from typing import Any, TypeVar, cast

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.script_run_context import SCRIPT_RUN_CONTEXT_ATTR_NAME, ScriptRunContext

StepSetup = Callable[[], AbstractContextManager[object]]
_Node = TypeVar("_Node", bound=Callable[..., Any])

_step_setup: ContextVar[StepSetup | None] = ContextVar("step_setup", default=None)


@contextmanager
def steps_set_up_by(setup: StepSetup) -> Iterator[None]:
    """Within this block, every step of the graph runs within setup()."""
    token = _step_setup.set(setup)
    try:
        yield
    finally:
        _step_setup.reset(token)


def in_caller_session(node: _Node) -> _Node:
    """node, run within the setup of whoever runs the graph (steps_set_up_by)."""

    # wraps keeps the signature, from which LangGraph sees what to pass in.
    @wraps(node)
    def run(*arguments: Any, **keywords: Any) -> Any:
        setup = _step_setup.get()
        with setup() if setup is not None else nullcontext():
            return node(*arguments, **keywords)

    return cast(_Node, run)


@contextmanager
def _in_session(context: ScriptRunContext) -> Iterator[None]:
    thread = threading.current_thread()
    before = getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME, None)
    if before is context:
        yield
        return
    add_script_run_ctx(thread, context)
    try:
        yield
    finally:
        # The worker may run a step of another session next.
        setattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME, before)


def carry_session() -> AbstractContextManager[object]:
    """For a call of the graph from a page: its steps run in this page's session."""
    context = get_script_run_ctx(suppress_warning=True)
    if context is None:
        return nullcontext()
    return steps_set_up_by(partial(_in_session, context))
