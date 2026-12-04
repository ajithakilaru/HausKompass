"""The Analytics page: usage of the assistant and RAG evaluation results.

The charts are in analytics_charts.py and the evaluation tab is in
evaluation_ui.py.
"""

from datetime import datetime

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.ai_events import (
    LIMIT_HIT,
    alert_due,
    alert_rate,
    error_rates,
    errors_today,
    event_counts,
)
from document_assistant.analytics import (
    answer_records,
    answers_per_day,
    answers_since,
    check_rates,
    counts_of,
    deadlines_by_month,
    documents_by_category,
    since,
    token_usage,
    tool_usage,
)
from document_assistant.analytics_charts import (
    answers_per_day_chart,
    bar_chart,
    deadlines_chart,
    error_rates_chart,
    similarity_histogram,
)
from document_assistant.app_log import log_error
from document_assistant.calendar_store import list_calendar_events
from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.conversation_store import list_conversations
from document_assistant.document_store import list_documents
from document_assistant.evaluation_ui import render_evaluation
from document_assistant.i18n import t
from document_assistant.languages import LANGUAGES
from document_assistant.model_choice import model_label
from document_assistant.token_usage import (
    KIND_LABELS,
    Usage,
    format_cost,
    total,
    usage_by,
    usage_records,
)

PERIODS = {"7 days": 7, "30 days": 30, "90 days": 90, "All time": None}


def _render_error_rates(start: datetime | None) -> None:
    """What went wrong in AI work: failed tools, skipped grading, failed answers."""
    st.subheader(t("Error rates"))
    try:
        counts = event_counts(start=start.date() if start else None)
        errors, requests = errors_today()
    except database.Error as error:
        log_error("error rates", error)
        st.caption(t("No errors were recorded in this period."))
        return
    if alert_due(errors, requests):
        st.warning(
            t(
                "Today {errors} error(s) came with {requests} AI request(s). "
                "That is above the alert threshold of {threshold}; the log "
                "has the details.",
                errors=errors,
                requests=requests,
                threshold=f"{alert_rate():.0%}",
            ),
            icon=":material/warning:",
        )
    rates = error_rates(counts)
    if rates.empty:
        st.caption(t("No errors were recorded in this period."))
    else:
        st.altair_chart(error_rates_chart(rates))
        st.caption(
            t(
                "Failed tool calls, skipped passage gradings, and failed "
                "answers per day, as a share of that day's AI requests."
            )
        )
    if limit_hits := int(counts.loc[counts["Event"] == LIMIT_HIT, "Count"].sum()):
        st.caption(t("The daily limit stopped {count} request(s).", count=limit_hits))


def _usage_table(usages: dict[str, Usage], name: str) -> None:
    """Calls, tokens, and cost per kind of work or per model."""
    cost_column = t("Cost (USD)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    name: label,
                    t("Model calls"): usage.calls,
                    t("Input tokens"): usage.input_tokens,
                    t("Output tokens"): usage.output_tokens,
                    cost_column: usage.cost,
                }
                for label, usage in usages.items()
            ]
        ),
        hide_index=True,
        column_config={cost_column: st.column_config.NumberColumn(format="%.4f")},
    )


def _render_token_usage(start: datetime | None, answers: pd.DataFrame) -> None:
    """Tokens and cost of all model calls in the period, and of the answers."""
    st.subheader(t("Tokens and cost"))
    try:
        # Usage is kept per local day.
        records = usage_records(start.astimezone().date() if start else None)
    except database.Error as error:
        st.error(t("Could not load the data for the dashboard: {error}", error=error))
        return
    answer_usage = token_usage(answers)
    if not records and answer_usage.empty:
        st.caption(t("No token counts were recorded in this period."))
        return

    used = total(record.usage for record in records)
    calls_column, input_column, output_column, cost_column = st.columns(4)
    calls_column.metric(t("Model calls"), f"{used.calls:,}", border=True)
    input_column.metric(t("Input tokens"), f"{used.input_tokens:,}", border=True)
    output_column.metric(t("Output tokens"), f"{used.output_tokens:,}", border=True)
    cost_column.metric(t("Cost (USD)"), format_cost(used.cost), border=True)
    st.caption(
        t(
            "Every call to the AI model, as OpenRouter reports it: answers, "
            "summaries, document details, forms, tax scans, the guide, and "
            "the evaluation. Counting began when this feature was added; "
            "embeddings are not included."
        )
    )
    if used.calls_without_cost:
        st.caption(
            t(
                "The cost of {count} call(s) was not reported and is missing "
                "from the sum.",
                count=used.calls_without_cost,
            )
        )

    kind_tab, model_tab, answers_tab = st.tabs(
        [t("By kind of work"), t("By model"), t("Chat answers")]
    )
    with kind_tab:
        if records:
            _usage_table(
                {
                    t(KIND_LABELS.get(kind, kind)): usage
                    for kind, usage in usage_by(records, "kind").items()
                },
                t("Kind of work"),
            )
        else:
            st.caption(t("No token counts were recorded in this period."))
    with model_tab:
        if records:
            _usage_table(
                {
                    model_label(model): usage
                    for model, usage in usage_by(records, "model").items()
                },
                t("Model"),
            )
        else:
            st.caption(t("No token counts were recorded in this period."))
    with answers_tab:
        if answer_usage.empty:
            st.caption(t("No token counts were recorded in this period."))
        else:
            answer_usage["Model"] = answer_usage["Model"].map(model_label)
            st.dataframe(
                answer_usage.rename(
                    columns={
                        "Model": t("Model"),
                        "Answers": t("Answers"),
                        "Input tokens": t("Input tokens"),
                        "Output tokens": t("Output tokens"),
                        "Cost": t("Cost (USD)"),
                    }
                ),
                hide_index=True,
                column_config={t("Cost (USD)"): st.column_config.NumberColumn(format="%.4f")},
            )
            st.caption(
                t(
                    "Tokens of all model calls behind each answer. The cost "
                    "is shown when OpenRouter reports it."
                )
            )


def _render_usage() -> None:
    try:
        conversations = list_conversations()
        documents = list_documents()
        events = list_calendar_events()
    except database.Error as error:
        st.error(t("Could not load the data for the dashboard: {error}", error=error))
        return

    period = st.segmented_control(
        t("Period"),
        list(PERIODS),
        default="30 days",
        format_func=t,
        key="analytics_period",
    )
    start = since(PERIODS.get(period or "All time"))
    answers = answers_since(answer_records(conversations), start)
    period_conversations = answers["conversation_id"].nunique()

    questions_column, conversations_column, documents_column, deadlines_column = st.columns(4)
    questions_column.metric(t("Questions answered"), len(answers), border=True)
    conversations_column.metric(t("Conversations"), period_conversations, border=True)
    documents_column.metric(t("Saved documents"), len(documents), border=True)
    deadlines_column.metric(
        t("Open deadlines"), sum(not event.done for event in events), border=True
    )

    if answers.empty:
        st.info(t("No answers in this period yet. Ask a question on the Documents page."))
        _render_token_usage(start, answers)
    else:
        st.subheader(t("Questions per day"))
        st.altair_chart(answers_per_day_chart(answers_per_day(answers)))

        tools_column, models_column = st.columns(2)
        with tools_column:
            st.subheader(t("Tool calls"))
            tools = tool_usage(answers)
            if tools.empty:
                st.caption(t("No tools were called in this period."))
            else:
                tools["Tool"] = tools["Tool"].map(lambda name: t(TOOL_LABELS.get(name) or str(name)))
                st.altair_chart(bar_chart(tools, "Tool", "Calls", t("Calls")))
                if failed := int(answers["failed_tools"].sum()):
                    st.caption(t("{count} tool call(s) failed.", count=failed))
        with models_column:
            st.subheader(t("AI models"))
            models = counts_of(answers["model"].map(model_label), "Model")
            st.altair_chart(bar_chart(models, "Model", "Count", t("Answers")))

        _render_token_usage(start, answers)

        languages_column, retrieval_column = st.columns(2)
        with languages_column:
            st.subheader(t("Answer languages"))
            languages = counts_of(
                answers["language"].map(
                    lambda code: LANGUAGES[code].native_name if code in LANGUAGES else t("unknown")
                ),
                "Language",
            )
            st.altair_chart(bar_chart(languages, "Language", "Count", t("Answers")))
        with retrieval_column:
            st.subheader(t("Retrieval quality"))
            similarities = answers["best_similarity"].dropna()
            if similarities.empty:
                st.caption(t("No retrieval data in this period."))
            else:
                st.altair_chart(similarity_histogram(similarities))
                st.caption(
                    t(
                        "Cosine similarity of the best passage per answer; "
                        "average {average}. Low values mean the question "
                        "matched the documents poorly.",
                        average=f"{similarities.mean():.2f}",
                    )
                )

        st.subheader(t("Answer checks"))
        rates = check_rates(answers)
        for column, (key, label) in zip(
            st.columns(5),
            [
                ("unverified_dates", t("Date warnings")),
                ("missing_citation", t("Missing citations")),
                ("removed_instructions", t("Injections removed")),
                ("withheld", t("Answers withheld")),
                ("declined", t("Requests declined")),
            ],
        ):
            column.metric(label, f"{rates[key]:.0%}", border=True)
        st.caption(t("Share of answers in this period that each local check flagged."))

    _render_error_rates(start)

    documents_column, deadlines_column = st.columns(2)
    with documents_column:
        st.subheader(t("Documents by category"))
        categories = documents_by_category(documents, start)
        if categories.empty:
            st.caption(t("No documents saved in this period."))
        else:
            st.altair_chart(bar_chart(categories, "Category", "Count", t("Documents")))
    with deadlines_column:
        st.subheader(t("Deadlines by month"))
        deadlines = deadlines_by_month(events)
        if deadlines.empty:
            st.caption(t("Your calendar is empty."))
        else:
            st.altair_chart(deadlines_chart(deadlines))


def render_analytics_page(
    api_key: str | None, embedding_model: str, chat_model_id: str
) -> None:
    st.title(t("Analytics"))
    st.caption(
        t(
            "How the assistant is used and how well it answers. Figures come "
            "from the local database; no question or answer text is shown "
            "outside the evaluation."
        )
    )
    usage_tab, evaluation_tab = st.tabs([t("Usage"), t("RAG evaluation")])
    with usage_tab:
        _render_usage()
    with evaluation_tab:
        render_evaluation(api_key, embedding_model, chat_model_id)
