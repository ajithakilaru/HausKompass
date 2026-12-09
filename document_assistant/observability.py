"""LLM observability with Langfuse: traces of what the models were asked.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set in `.env`.
When it is on, every piece of AI work becomes one trace in the Langfuse
project of whoever runs the app:

    answer-question                (the root: the question in, the answer out)
      run-answer-graph             (the LangGraph graph)
        retrieve > search-documents      (a retriever observation)
        grade > grade-passages           (a generation)
        model > generate-answer          (a generation per model call)
        tools > calculate_date ...       (a tool observation per call)
        check, revise ...

The structure follows Langfuse's guide "What does a good trace look like?":
one trace per unit of work, stable verb-first names, the user's message and
the answer as input and output of the root, generations and tools typed as
such, and the account, the conversation (session), and the feature as
attributes. The app's own checks of an answer are sent as scores.

What is sent is what the AI model itself receives: masked text. On top of
that, every span passes redact() when it is exported, a second net of the
rule-based masking, in case a later change traces something unmasked. An
account is named by a hash, never by its e-mail address.

Langfuse is open source and can be self-hosted; LANGFUSE_BASE_URL names
the server (the EU cloud by default).
"""

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from document_assistant.app_log import log_error, set_trace_id_provider
from document_assistant.pii_masking import redact

PUBLIC_KEY_VARIABLE = "LANGFUSE_PUBLIC_KEY"
SECRET_KEY_VARIABLE = "LANGFUSE_SECRET_KEY"
BASE_URL_VARIABLE = "LANGFUSE_BASE_URL"
DEFAULT_BASE_URL = "https://cloud.langfuse.com"
# Keeps test questions out of the figures of real use.
EVALUATION_ENVIRONMENT = "evaluation"
# The name of the graph run inside an answer's trace.
GRAPH_RUN_NAME = "run-answer-graph"
# The checks of an answer that are sent as scores, by ChatAnswer field.
ANSWER_SCORES = {
    "unverified_dates": "date-warning",
    "missing_citation": "missing-citation",
    "withheld": "withheld",
    "declined": "declined",
    "revised": "revised",
}
# The functions that choose the next node of the graph. They hold no input
# or output of their own and would only clutter the tree.
_ROUTER_PREFIXES = ("_after_", "_next_round", "route_after_")
# Attribute values are short; longer ones are cut.
_MAX_METADATA_CHARACTERS = 190


def tracing_configured() -> bool:
    return bool(os.getenv(PUBLIC_KEY_VARIABLE) and os.getenv(SECRET_KEY_VARIABLE))


def tracing_base_url() -> str:
    """The Langfuse server the traces go to."""
    return os.getenv(BASE_URL_VARIABLE) or os.getenv("LANGFUSE_HOST") or DEFAULT_BASE_URL


def account_label(user_id: str | None) -> str | None:
    """A stable name for an account that does not reveal who it is."""
    if not user_id:
        return None
    return "account-" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]


# The parts of the answer graph's state that repeat the system prompt.
_REPEATED_STATE = ("instructions", "context")
_TYPE_ATTRIBUTE = "langfuse.observation.type"
# Graph steps are recorded as chains; the root and model calls are not.
_STEP_TYPES = ("chain",)
_INPUT_OUTPUT = ("langfuse.observation.input", "langfuse.observation.output")
# Identifiers, not text: left as they are.
_NOT_TEXT = ("user.id", "session.id", "langfuse.trace.name", "langfuse.trace.tags")


def compact_state(text: str) -> str:
    """The state of the answer graph without the prompt it repeats.

    Every step of the graph is recorded with the whole state, which
    holds the instructions and the context message. The model calls show
    both in full; in the steps around them they are named, not repeated.
    """
    if not any(f'"{key}"' in text for key in _REPEATED_STATE):
        return text
    try:
        state = json.loads(text)
    except ValueError:
        return text
    if not isinstance(state, dict):
        return text
    for key in _REPEATED_STATE:
        if isinstance(state.get(key), str):
            state[key] = (
                f"[{len(state[key]):,} characters; see the input of the model calls]"
            )
    return json.dumps(state, ensure_ascii=False)


def _redacted(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return tuple(redact(item) for item in value)
    return value


def redact_spans(*, params: Any) -> Any:
    """Redact personal data in every span that is about to be sent.

    This runs at export, on the final text of each span (prompts, replies,
    tool results, graph state), whatever kind of object it came from.
    """
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        is_step = span.attributes.get(_TYPE_ATTRIBUTE) in _STEP_TYPES
        changed = {}
        for key, value in span.attributes.items():
            if key in _NOT_TEXT:
                continue
            sent = _redacted(value)
            if is_step and key in _INPUT_OUTPUT and isinstance(sent, str):
                sent = compact_state(sent)
            if sent != value:
                changed[key] = sent
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


def export_span(span: Any) -> bool:
    """Whether a span is worth sending: Langfuse's own choice, without routers."""
    from langfuse.span_filter import is_default_export_span

    return is_default_export_span(span) and not span.name.startswith(_ROUTER_PREFIXES)


# Tests collect the spans here instead of sending them.
_span_exporter: Any = None


@lru_cache(maxsize=1)
def _client():
    """The Langfuse client of this process; None when tracing is off."""
    if not tracing_configured():
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=os.environ[PUBLIC_KEY_VARIABLE],
        secret_key=os.environ[SECRET_KEY_VARIABLE],
        base_url=tracing_base_url(),
        mask_otel_spans=redact_spans,
        should_export_span=export_span,
        span_exporter=_span_exporter,
    )


def _safe_client():
    # Observability must never stop the app.
    try:
        return _client()
    except Exception as error:  # noqa: BLE001
        log_error("tracing", error)
        return None


def reported_cost(response: Any) -> float | None:
    """What a model call cost in US dollars, if the provider said so.

    OpenRouter reports the cost of every call. Langfuse works costs out
    from its own price list, which does not know every model.
    """
    try:
        metadata = response.generations[-1][-1].message.response_metadata
        cost = (metadata.get("token_usage") or {}).get("cost")
    except (AttributeError, IndexError):
        return None
    return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None


@lru_cache(maxsize=1)
def _handler_class() -> type:
    from langfuse.langchain import CallbackHandler

    class TracingHandler(CallbackHandler):
        """Langfuse's LangChain handler, with the cost the provider reports."""

        def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
            try:
                cost = reported_cost(response)
                # The generation of this call, still open at this point.
                generation = getattr(self, "_runs", {}).get(run_id)
                if cost is not None and generation is not None:
                    generation.update(cost_details={"total": cost})
            except Exception as error:  # noqa: BLE001
                log_error("tracing cost", error)
            return super().on_llm_end(
                response, run_id=run_id, parent_run_id=parent_run_id, **kwargs
            )

    return TracingHandler


def new_tracing_handler() -> BaseCallbackHandler | None:
    """A LangChain callback that records model calls; None when tracing is off.

    Attached to a chat model, it records every call of that model as a
    generation, under the trace that is open at the time (see trace_work).
    """
    if _safe_client() is None:
        return None
    try:
        return _handler_class()(public_key=os.environ[PUBLIC_KEY_VARIABLE])
    except Exception as error:  # noqa: BLE001
        log_error("tracing", error)
        return None


def tracing_handler_of(model: Any) -> BaseCallbackHandler | None:
    """The tracing handler attached to a chat model, if there is one."""
    for callback in getattr(model, "callbacks", None) or []:
        if hasattr(callback, "last_trace_id"):
            return callback
    return None


def graph_config(model: Any) -> dict:
    """The run configuration that records the answer graph's steps.

    The handler of the chat model is passed to the graph as well, so its
    nodes, tools, and model calls form one tree.
    """
    handler = tracing_handler_of(model)
    if handler is None:
        return {}
    return {"callbacks": [handler], "run_name": GRAPH_RUN_NAME}


class WorkTrace:
    """The open trace of one piece of work; does nothing when tracing is off."""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    @property
    def trace_id(self) -> str | None:
        return getattr(self._span, "trace_id", None)

    def set_input(self, value: Any) -> None:
        """Set what the work was asked, when it is only known inside the block."""
        if self._span is None:
            return
        try:
            self._span.update(input=value)
        except Exception as error:  # noqa: BLE001
            log_error("tracing", error)

    def output(self, value: Any, **metadata: Any) -> None:
        """Set what the work produced, and details worth filtering by."""
        if self._span is None:
            return
        try:
            self._span.update(output=value, metadata=_attributes(metadata) or None)
        except Exception as error:  # noqa: BLE001
            log_error("tracing", error)

    def score(self, scores: Mapping[str, float | bool | None]) -> None:
        """Attach scores to the trace; a value of None is left out."""
        if self._span is None:
            return
        try:
            for name, value in scores.items():
                if value is None:
                    continue
                self._span.score_trace(
                    name=name,
                    value=float(value),
                    data_type="BOOLEAN" if isinstance(value, bool) else "NUMERIC",
                )
        except Exception as error:  # noqa: BLE001
            log_error("tracing scores", error)


def _attributes(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Metadata as Langfuse takes it: short texts, nothing empty."""
    return {
        key: str(value)[:_MAX_METADATA_CHARACTERS]
        for key, value in (metadata or {}).items()
        if value not in (None, "")
    }


@contextmanager
def trace_work(
    name: str,
    *,
    input: Any = None,
    as_type: str = "span",
    account: str | None = None,
    session: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    environment: str | None = None,
    enabled: bool = True,
) -> Iterator[WorkTrace]:
    """One piece of AI work as one trace: `with trace_work("answer-question") as trace:`.

    name is stable and says what is done, verb first; what differs per run
    goes into metadata. Model calls and graph runs inside the block become
    its children. With tracing off, or enabled False, the block just runs.
    """
    client = _safe_client() if enabled else None
    if client is None:
        yield WorkTrace()
        return
    stack = ExitStack()
    span = None
    try:
        from langfuse import propagate_attributes

        # The attributes come first, so the root and all its children carry them.
        stack.enter_context(
            propagate_attributes(
                trace_name=name,
                user_id=account,
                session_id=session,
                metadata=_attributes(metadata) or None,
                tags=tags,
                environment=environment,
            )
        )
        span = stack.enter_context(
            client.start_as_current_observation(name=name, as_type=as_type, input=input)
        )
    except Exception as error:  # noqa: BLE001
        log_error("tracing", error)
        stack.close()
        stack = ExitStack()
        span = None
    with stack:
        yield WorkTrace(span)


def traced(
    name: str,
    *,
    input: Callable[..., Any] | None = None,
    output: Callable[[Any], Any] | None = None,
    **options: Any,
) -> Callable:
    """Make every call of a function one trace_work() trace.

    input gets the call's arguments and output its result; each returns
    what the trace should show, which must be masked text.
    """

    def decorate(function: Callable) -> Callable:
        @wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not tracing_configured():
                return function(*args, **kwargs)
            shown = input(*args, **kwargs) if input is not None else None
            with trace_work(name, input=shown, **options) as trace:
                result = function(*args, **kwargs)
                if output is not None:
                    trace.output(output(result))
                return result

        return wrapper

    return decorate


@contextmanager
def tracing_scope(account: str | None) -> Iterator[None]:
    """Name the account for every trace started inside the block."""
    if account is None or _safe_client() is None:
        yield
        return
    stack = ExitStack()
    try:
        from langfuse import propagate_attributes

        stack.enter_context(propagate_attributes(user_id=account))
    except Exception as error:  # noqa: BLE001
        log_error("tracing", error)
    with stack:
        yield


@lru_cache(maxsize=1)
def _token_counter() -> Callable[[str], int] | None:
    """Counts tokens the way the embedding models do; None if it cannot."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception as error:  # noqa: BLE001
        log_error("tracing tokens", error)
        return None
    return lambda text: len(encoding.encode(text))


@contextmanager
def trace_embedding(
    name: str, model: str, texts: list[str]
) -> Iterator[Callable[[int, int], None]]:
    """Record a call of the embedding model: `with trace_embedding(...) as done:`.

    Call done(number of vectors, their length) when the vectors are
    there. The masked texts are the input: one text as it is, several
    as their number and size. With tracing off, nothing is recorded.
    """
    client = _safe_client()
    if client is None:
        yield lambda vectors, dimensions: None
        return
    stack = ExitStack()
    span = None
    try:
        count = _token_counter()
        shown: Any = (
            texts[0]
            if len(texts) == 1
            else {"texts": len(texts), "characters": sum(len(text) for text in texts)}
        )
        span = stack.enter_context(
            client.start_as_current_observation(
                name=name,
                as_type="embedding",
                model=model,
                input=shown,
                usage_details={"input": sum(count(text) for text in texts)} if count else None,
            )
        )
    except Exception as error:  # noqa: BLE001
        log_error("tracing", error)
        stack.close()
        stack = ExitStack()
        span = None

    def done(vectors: int, dimensions: int) -> None:
        if span is None:
            return
        try:
            span.update(output={"vectors": vectors, "dimensions": dimensions})
        except Exception as error:  # noqa: BLE001
            log_error("tracing", error)

    with stack:
        yield done


def current_trace_id() -> str | None:
    """The ID of the trace that is open here; None when tracing is off."""
    client = _safe_client()
    return client.get_current_trace_id() if client is not None else None


# Log entries name the trace they were written in.
set_trace_id_provider(current_trace_id)


def answer_scores(answer: Any) -> dict[str, bool]:
    """The app's own checks of a chat answer, as scores of its trace."""
    return {label: bool(getattr(answer, field)) for field, label in ANSWER_SCORES.items()}


def flush_traces() -> None:
    """Send what is still waiting, before a command-line run ends."""
    client = _safe_client()
    if client is not None:
        client.flush()
