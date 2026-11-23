"""The Analytics page: usage of the assistant and RAG evaluation results."""

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from document_assistant import database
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
from document_assistant.app_log import log_error
from document_assistant.calendar_store import list_calendar_events
from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.conversation_store import list_conversations, local_time
from document_assistant.developer_access import is_developer
from document_assistant.document_ai import create_chat_model
from document_assistant.document_embeddings import create_embeddings_model
from document_assistant.document_store import list_documents
from document_assistant.i18n import t
from document_assistant.languages import LANGUAGES
from document_assistant.model_choice import model_ids, model_label
from document_assistant.rag_evaluation import (
    JUDGE_TEMPERATURE,
    METRIC_DESCRIPTIONS,
    METRICS,
    RIGHT_ANSWER,
    EvaluationRun,
    case_stability,
    default_judge_model,
    delete_evaluation_run,
    list_evaluation_runs,
    load_cases,
    metric_spread,
    model_family,
    run_evaluation,
    save_evaluation_run,
)
from document_assistant.token_usage import (
    KIND_LABELS,
    Usage,
    format_cost,
    total,
    usage_by,
    usage_records,
)
from document_assistant.usage_limit import use_ai_requests
from document_assistant.usage_ui import tracing_callbacks, usage_tracker

# Categorical slots 1 and 2 of the chart palette, and a recessive gray.
BLUE = "#2a78d6"
GRAY = "#a3a29b"
ROW_HEIGHT = 28
PERIODS = {"7 days": 7, "30 days": 30, "90 days": 90, "All time": None}


def _bar_chart(
    data: pd.DataFrame, category: str, value: str, value_title: str, percent: bool = False
) -> alt.Chart:
    """Horizontal bars for one series, largest first."""
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X(
                f"{value}:Q",
                title=value_title,
                scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(domainMin=0),
                axis=alt.Axis(format=".0%" if percent else "d", tickCount=5),
            ),
            y=alt.Y(f"{category}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=[
                alt.Tooltip(f"{category}:N", title=t(category)),
                alt.Tooltip(f"{value}:Q", title=value_title, format=".0%" if percent else "d"),
            ],
        )
        .properties(height=ROW_HEIGHT * len(data) + 40)
    )


def _answers_per_day_chart(data: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Day:T", title=None, axis=alt.Axis(format="%d.%m.", labelAngle=0)),
            y=alt.Y("Answers:Q", title=t("Answers"), axis=alt.Axis(tickMinStep=1)),
            tooltip=[
                alt.Tooltip("Day:T", title=t("Date"), format="%d.%m.%Y"),
                alt.Tooltip("Answers:Q", title=t("Answers")),
            ],
        )
        .properties(height=220)
    )


def _similarity_histogram(similarities: pd.Series) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"Similarity": similarities}))
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Similarity:Q",
                bin=alt.Bin(extent=[0, 1], step=0.05),
                title=t("Best passage similarity"),
            ),
            y=alt.Y("count():Q", title=t("Answers"), axis=alt.Axis(tickMinStep=1)),
            tooltip=[
                alt.Tooltip("Similarity:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title=t("Similarity")),
                alt.Tooltip("count():Q", title=t("Answers")),
            ],
        )
        .properties(height=220)
    )


def _deadlines_chart(data: pd.DataFrame) -> alt.Chart:
    data = data.assign(Status=data["Status"].map(t))
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("Month:T", title=None, axis=alt.Axis(format="%m.%Y", labelAngle=0)),
            y=alt.Y("Deadlines:Q", title=t("Deadlines"), axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=[t("Open"), t("Done")], range=[BLUE, GRAY]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Month:T", title=t("Month"), format="%m.%Y"),
                alt.Tooltip("Status:N", title=t("Status")),
                alt.Tooltip("Deadlines:Q", title=t("Deadlines")),
            ],
        )
        .properties(height=220)
    )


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
        st.altair_chart(_answers_per_day_chart(answers_per_day(answers)))

        tools_column, models_column = st.columns(2)
        with tools_column:
            st.subheader(t("Tool calls"))
            tools = tool_usage(answers)
            if tools.empty:
                st.caption(t("No tools were called in this period."))
            else:
                tools["Tool"] = tools["Tool"].map(lambda name: t(TOOL_LABELS.get(name, name)))
                st.altair_chart(_bar_chart(tools, "Tool", "Calls", t("Calls")))
                if failed := int(answers["failed_tools"].sum()):
                    st.caption(t("{count} tool call(s) failed.", count=failed))
        with models_column:
            st.subheader(t("AI models"))
            models = counts_of(answers["model"].map(model_label), "Model")
            st.altair_chart(_bar_chart(models, "Model", "Count", t("Answers")))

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
            st.altair_chart(_bar_chart(languages, "Language", "Count", t("Answers")))
        with retrieval_column:
            st.subheader(t("Retrieval quality"))
            similarities = answers["best_similarity"].dropna()
            if similarities.empty:
                st.caption(t("No retrieval data in this period."))
            else:
                st.altair_chart(_similarity_histogram(similarities))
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

    documents_column, deadlines_column = st.columns(2)
    with documents_column:
        st.subheader(t("Documents by category"))
        categories = documents_by_category(documents, start)
        if categories.empty:
            st.caption(t("No documents saved in this period."))
        else:
            st.altair_chart(_bar_chart(categories, "Category", "Count", t("Documents")))
    with deadlines_column:
        st.subheader(t("Deadlines by month"))
        deadlines = deadlines_by_month(events)
        if deadlines.empty:
            st.caption(t("Your calendar is empty."))
        else:
            st.altair_chart(_deadlines_chart(deadlines))


def _run_label(run: EvaluationRun) -> str:
    return (
        f"{local_time(run.created_at)} · {model_label(run.chat_model)} · "
        + t("judge {model}", model=model_label(run.judge_model))
    )


def _format(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def _delete_run(run_id: str) -> None:
    # Checked again here: this runs on the server for whoever clicked.
    if not is_developer():
        return
    try:
        delete_evaluation_run(run_id)
    except database.Error as error:
        log_error("delete evaluation run", error)
        return
    st.session_state.pop("evaluation_run", None)


# The most runs compared for stability.
STABILITY_RUNS = 5


def comparable_runs(run: EvaluationRun, runs: list[EvaluationRun]) -> list[EvaluationRun]:
    """The run and the runs before it with the same model on the same questions."""
    questions = {result.case_id for result in run.results}
    start = runs.index(run)
    return [
        other
        for other in runs[start:]
        if other.chat_model == run.chat_model
        and {result.case_id for result in other.results} == questions
    ][:STABILITY_RUNS]


def _render_stability(run: EvaluationRun, runs: list[EvaluationRun]) -> None:
    """How much the scores and single questions change from run to run."""
    compared = comparable_runs(run, runs)
    st.subheader(t("Stability across runs"))
    if len(compared) < 2:
        st.caption(
            t(
                "Run the same questions with the same model again to see how much "
                "the scores vary, or from a terminal: "
                "`uv run python -m document_assistant.rag_evaluation --repeat 3`."
            )
        )
        return
    spread = metric_spread(compared)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    t("Metric"): t(METRICS[metric]),
                    t("Mean"): mean,
                    t("Lowest"): lowest,
                    t("Highest"): highest,
                }
                for metric, (mean, lowest, highest) in spread.items()
            ]
        ),
        hide_index=True,
        column_config={
            t(label): st.column_config.NumberColumn(t(label), format="%.2f")
            for label in ("Mean", "Lowest", "Highest")
        },
    )
    stability = case_stability(compared)
    changing = [case for case in stability if case.right < case.runs]
    st.caption(
        t(
            "{runs} runs of {model} on the same {count} questions. Right in every "
            "run: {stable}. A question counts as right at a correctness of {right} "
            "or more.",
            runs=len(compared),
            model=model_label(run.chat_model),
            count=len(stability),
            stable=sum(case.right == case.runs for case in stability),
            right=RIGHT_ANSWER,
        )
    )
    if changing:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        t("Question"): case.case_id,
                        t("Right"): t("{right} of {runs}", right=case.right, runs=case.runs),
                        t("Lowest"): case.lowest,
                        t("Highest"): case.highest,
                    }
                    for case in sorted(changing, key=lambda case: case.right / case.runs)
                ]
            ),
            hide_index=True,
            column_config={
                t(label): st.column_config.NumberColumn(t(label), format="%.2f")
                for label in ("Lowest", "Highest")
            },
        )


def _render_evaluation_results(runs: list[EvaluationRun]) -> None:
    runs_by_id = {run.run_id: run for run in runs}
    run_id = st.selectbox(
        t("Evaluation run"),
        list(runs_by_id),
        format_func=lambda run_id: _run_label(runs_by_id[run_id]),
        key="evaluation_run",
    )
    run = runs_by_id[run_id]
    if is_developer():
        # Test runs pile up; whoever runs them can clear out the old ones.
        st.button(
            t("Delete this run"),
            key=f"delete_run_{run.run_id}",
            on_click=_delete_run,
            args=(run.run_id,),
            icon=":material/delete:",
            help=t("Removes this evaluation run and its results. It cannot be undone."),
        )
    index = runs.index(run)
    averages = run.averages()
    previous = runs[index + 1].averages() if index + 1 < len(runs) else {}
    metric_keys = list(METRICS)
    for row_start in range(0, len(metric_keys), 4):
        for column, metric in zip(st.columns(4), metric_keys[row_start : row_start + 4]):
            value = averages[metric]
            delta = (
                value - previous[metric]
                if value is not None and previous.get(metric) is not None
                else None
            )
            column.metric(
                t(METRICS[metric]),
                _format(value),
                None if delta is None else f"{delta:+.2f}",
                help=t(METRIC_DESCRIPTIONS[metric]),
                border=True,
            )
    st.caption(
        t(
            "{count} questions in {languages} languages · changes are compared "
            "with the run before.",
            count=len(run.results),
            languages=len({result.language for result in run.results}),
        )
    )

    st.subheader(t("Results per question"))
    table = pd.DataFrame(
        [
            {
                "Question": result.case_id,
                "Language": result.language,
                **{METRICS[metric]: getattr(result, metric) for metric in METRICS},
                "Seconds": round(result.seconds, 1),
            }
            for result in run.results
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Question": st.column_config.TextColumn(t("Question")),
            "Language": st.column_config.TextColumn(t("Language")),
            "Seconds": st.column_config.NumberColumn(t("Seconds"), format="%.1f"),
            **{
                label: st.column_config.ProgressColumn(
                    t(label), min_value=0.0, max_value=1.0, format="%.2f"
                )
                for label in METRICS.values()
            },
        },
    )

    weak = [
        result
        for result in run.results
        if result.error
        or min(
            (value for metric in METRICS if (value := getattr(result, metric)) is not None),
            default=1.0,
        )
        < 0.75
    ]
    case_ids = [result.case_id for result in run.results]
    selected = st.selectbox(
        t("Look at a question"),
        case_ids,
        index=case_ids.index(weak[0].case_id) if weak else 0,
        key="evaluation_case",
    )
    result = run.results[case_ids.index(selected)]
    with st.container(border=True):
        st.markdown(f"**{t('Question')}:** {result.question}")
        st.markdown(f"**{t('Answer')}:**")
        st.markdown(result.answer or "–")
        st.caption(
            t("Retrieved documents: {documents}", documents=", ".join(result.retrieved_documents) or "–")
            + " · "
            + t("Tools: {tools}", tools=", ".join(result.tools) or "–")
        )
        if result.judge_reasoning:
            st.caption(t("Judge: {reasoning}", reasoning=result.judge_reasoning))
        if result.error:
            st.error(result.error)
    if weak:
        st.caption(
            t(
                "{count} question(s) scored below 0.75 on some metric or failed; "
                "the first is selected.",
                count=len(weak),
            )
        )

    _render_stability(run, runs)

    if len(runs) > 1:
        st.subheader(t("All runs"))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        t("Run"): local_time(other.created_at),
                        t("AI model"): model_label(other.chat_model),
                        **{
                            t(METRICS[metric]): value
                            for metric, value in other.averages().items()
                        },
                    }
                    for other in runs
                ]
            ),
            hide_index=True,
        )


def _render_evaluation_runner(
    api_key: str | None, embedding_model: str, chat_model_id: str
) -> None:
    with st.expander(t("Run a new evaluation")):
        if api_key is None:
            st.info(t("Add your OpenRouter API key to the `.env` file to run an evaluation."))
            return
        cases = load_cases()
        st.caption(
            t(
                "Asks {count} test questions about the synthetic documents in "
                "{languages} languages, with the same pipeline as the chat, and "
                "scores each answer with a judge model. This takes a few minutes "
                "and costs a few cents on OpenRouter. The test documents are kept "
                "apart from your saved documents.",
                count=len(cases),
                languages=len({case.language for case in cases}),
            )
        )
        options = model_ids(chat_model_id)
        model_column, judge_column = st.columns(2)
        chat_model = model_column.selectbox(
            t("AI model"), options, index=options.index(chat_model_id), format_func=model_label
        )
        # A judge from another provider than the chosen model is preselected.
        suggested_judge = default_judge_model(chat_model)
        judge_options = model_ids(suggested_judge)
        judge_model = judge_column.selectbox(
            t("Judge model"),
            judge_options,
            index=judge_options.index(suggested_judge),
            format_func=model_label,
        )
        if model_family(judge_model) == model_family(chat_model):
            st.warning(
                t(
                    "The judge and the AI model are from the same provider, so "
                    "the judge may favour answers of its own family. Choose a "
                    "judge from another provider for a fairer score."
                )
            )
        if not st.button(t("Run evaluation"), type="primary", icon=":material/play_arrow:"):
            return
        if not use_ai_requests("evaluation", len(cases)):
            return
        progress = st.progress(0.0, text=t("Starting..."))

        def report(number: int, result) -> None:
            progress.progress(
                number / len(cases),
                text=t(
                    "{number} of {count}: {case}", number=number, count=len(cases), case=result.case_id
                ),
            )

        try:
            run = run_evaluation(
                create_chat_model(
                    api_key, chat_model, callbacks=[usage_tracker(), *tracing_callbacks()]
                ),
                create_chat_model(
                    api_key,
                    judge_model,
                    JUDGE_TEMPERATURE,
                    callbacks=[usage_tracker(), *tracing_callbacks()],
                ),
                create_embeddings_model(api_key, embedding_model),
                embedding_model,
                cases,
                on_result=report,
            )
            save_evaluation_run(run)
        except (OSError, database.Error) as error:
            st.error(t("The evaluation could not be completed: {error}", error=error))
            return
        # Show the new run.
        st.session_state.evaluation_run = run.run_id
        st.rerun()


def _render_evaluation(
    api_key: str | None, embedding_model: str, chat_model_id: str
) -> None:
    st.caption(
        t(
            "The RAG evaluation asks labelled test questions about the "
            "synthetic documents and scores retrieval locally and answers with "
            "an LLM judge, in the style of RAGAs. The judge sees only masked text."
        )
    )
    with st.expander(t("What the metrics mean")):
        for metric, label in METRICS.items():
            st.markdown(f"- **{t(label)}**: {t(METRIC_DESCRIPTIONS[metric])}")
    # Choosing models and spending the budget on a test run is developer work.
    if is_developer():
        _render_evaluation_runner(api_key, embedding_model, chat_model_id)
    try:
        runs = list_evaluation_runs()
    except database.Error as error:
        st.error(t("Could not load the evaluation runs: {error}", error=error))
        return
    if not runs:
        st.info(
            t(
                "No evaluation runs yet. Run one above, or from a terminal with "
                "`uv run python -m document_assistant.rag_evaluation`."
            )
        )
        return
    _render_evaluation_results(runs)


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
        _render_evaluation(api_key, embedding_model, chat_model_id)
