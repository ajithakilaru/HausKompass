"""The "RAG evaluation" tab of the Analytics page: start a run and read its results."""

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.conversation_store import local_time
from document_assistant.developer_access import is_developer
from document_assistant.document_ai import create_chat_model
from document_assistant.document_embeddings import create_embeddings_model
from document_assistant.evaluation_cases import (
    METRIC_DESCRIPTIONS,
    METRICS,
    EvaluationRun,
    load_cases,
)
from document_assistant.evaluation_judge import JUDGE_TEMPERATURE, default_judge_model, model_family
from document_assistant.evaluation_stability import RIGHT_ANSWER, case_stability, metric_spread
from document_assistant.evaluation_store import (
    delete_evaluation_run,
    list_evaluation_runs,
    save_evaluation_run,
)
from document_assistant.i18n import t
from document_assistant.model_choice import model_ids, model_label
from document_assistant.rag_evaluation import run_evaluation
from document_assistant.usage_limit import use_ai_requests
from document_assistant.usage_ui import tracing_callbacks, usage_tracker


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
            before = previous.get(metric)
            delta = value - before if value is not None and before is not None else None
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


def render_evaluation(api_key: str | None, embedding_model: str, chat_model_id: str) -> None:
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
