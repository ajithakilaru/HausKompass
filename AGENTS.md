# Instructions for coding agents

HausKompass is a Streamlit app that reads German household and business
letters, masks personal data, and answers questions about them with an
agentic RAG graph (LangGraph, OpenRouter). This file tells a coding agent
(Claude Code, Codex, or another) how to change it without breaking what the
app promises its users. The README explains the app; this file explains the
rules.

## Before you change anything

- Read the module's docstring and the README section it links to. Most
  modules start with why they exist and what they must not do.
- Find the tests of the module (`tests/test_<module>.py`) and run them first,
  so you know they passed before your change.
- Plan a change that touches more than one module before editing, and say
  which tests and docs it will change.

## Rules the code depends on

1. **Every text for an AI service goes through `prepare_for_ai`**
   (`prepared_text.py`): personal data masked, planted instructions removed.
   Never send a letter, a question, or a tool result to a model or an
   embedding service any other way. Unmask only for local display.
2. **The model never calculates dates.** Dates come from a letter, a tool
   (`calculate_date`, `check_working_day`, `list_due_dates`), or the user;
   `answer_checks.py` flags any other date. Do not weaken that check.
3. **Nothing is saved without the user's click.** Calendar entries and
   memories are suggested by a tool, and the graph pauses
   (`checkpoint_store.py`) until the user decides.
4. **Data in the prompt stays data.** The system message holds only the
   app's instructions (`chat_prompt.py`); the date, the letters, memories,
   and excerpts go in the context message, each in its own tags.
5. **A released schema step is never edited or reordered.** Append a new
   step in `schema_steps_more.py` and its way back in `schema_rollback.py`.
6. **Every text shown to a user goes through `t()`** (`i18n.py`), with the
   English text as the key, and gets a translation in each file in
   `locales/`. `tests/test_i18n.py` fails when one is missing or changes a
   `{placeholder}`.
7. **One concern per module, at most 750 lines.** `tests/test_module_size.py`
   fails above that; split the module by job before it gets there.
8. **No secrets or user data in Git**: `.env`, `data/`, and
   `.streamlit/secrets.toml` are ignored; never add them, and never print
   a key.

## Checking a change

The same gate runs in CI (`.github/workflows/tests.yml`) on every push:

```powershell
uv run ruff check .                                   # style and likely bugs
uv run mypy                                           # types, every file
$env:HAUSKOMPASS_FAST_TESTS = "1"; uv run python -m unittest discover -s tests   # fast tier
uv run python -m unittest discover -s tests           # everything, before a commit
```

- Tests use scripted models and temporary databases; they need no API key.
  Mark a test that takes seconds with `@slow` (`tests/speed.py`).
- Write a test that fails without your change, then make it pass.
- Coverage must stay at or above 88 % (`fail_under` in `pyproject.toml`).

**A change to what the model is told or sees** (a prompt in `chat_prompt.py`
or `scope_guard.py`, a tool, the grader, retrieval) also needs the RAG
evaluation, which the tests cannot replace:

```powershell
uv run python -m document_assistant.rag_evaluation --case <case-id> --repeat 3   # the question you fixed
uv run python -m document_assistant.rag_evaluation --check-floors                # every question, against the floors
```

Report the scores before and after. A fix that lowers another question's
score is not done. Never lower a floor in `evaluation/quality_floors.json`
to make a run pass.

## Finishing a change

- Update the README section of the feature (a business page's is in
  `docs/business-workspace.md`, evaluation runs in `docs/evaluation.md`), the in-app guide
  (`app_guide/guide.md`) when users see the change, and
  `project-structure.json` when you add or remove a file.
- Write plainly: short sentences, the user's words, no marketing.
- Commit messages: a subject in the imperative ("Add …", "Fix …"), then what
  changed and why. Keep unrelated changes in separate commits.
- Do not commit or push unless the person asked you to.
