# Project structure

Every file of the app, by folder. `project-structure.json` lists every
tracked file; tests and CI are described in the
[README](../README.md#tests-and-ci).


```text
app.py                     Starts the app
document_assistant/
├── ui.py                  Sign-in, navigation, shared settings
├── demo_samples.py        The sample letters the demo offers to download
├── documents_ui.py        Documents page: upload, analysis, saving
├── chat_ui.py, chat_message_ui.py, document_chat_ui.py   The chats and their messages
├── chat_graph.py          The answer pipeline as a LangGraph graph
├── chat_state.py          The graph's shared state and context
├── chat_retrieval.py      Search, grading, and second-search nodes
├── passage_grading.py     Agentic RAG: grades passages, asks for a second search
├── chat_prompt.py         The chat model's instructions
├── chat_tools.py          The AI's tools
├── chat_records.py        A chat answer and its tool calls; the document open in a chat
├── library_search.py      The search of the saved documents as the chat uses it
├── due_dates.py           Date arithmetic, the list of due dates, yearly deadlines
├── calendar_suggestions.py   Calendar entries the AI suggests
├── tool_registry.py, tools_ui.py, plugins.py   Tool switches and plugin loading
├── answer_checks.py       Answer checks: dates, citations, skipped tools
├── scope_guard.py         Declines requests out of scope
├── graph_ui.py, workflow_ui.py   The answer graph and the Workflow page
├── document_ai.py         Summaries and model setup
├── document_extraction.py Letter types, schemas, evidence checks
├── document_embeddings.py, document_search.py   Embeddings and search
├── document_store.py, database.py   The encrypted per-account databases
├── backups.py             Checked, encrypted backups of every database, and restore
├── workspaces.py, workspace_ui.py   Personal and business workspaces of an account
├── business_dashboard_ui.py   The first page of a business workspace
├── business_home_ui.py   The Profile & inbox page: the profile and the inbox, a tab each
├── business_profile.py, business_profile_ui.py   The profile of a business: entries, checks, history
├── business_inbox_ui.py, business_intake.py   The inbox: add, filter, search, check business documents
├── business_classifier.py, business_documents.py   Category, direction, values; their storage
├── einvoice.py            XRechnung and ZUGFeRD invoices
├── invoices.py, invoice_reading.py   Invoices: values, payment status, history; reading them
├── invoice_checks.py      Findings, duplicates, links, totals of invoices
├── invoices_ui.py, invoice_detail_ui.py   The Invoices page and one invoice
├── shown_time.py          A saved time shown in the user's time zone
├── invoice_payments.py, invoice_payments_ui.py   Payments of invoices in the cash flow
├── cash_flow.py, cash_flow_opening.py, cash_flow_queries.py   Cash flow: transactions, opening balance; filter, sort, pages, sums
├── cash_flow_categories.py, cash_flow_recurring.py   Categories; recurring and planned entries
├── cash_flow_ui.py, cash_flow_plan_ui.py   The Cash flow page and its tabs
├── cash_flow_dashboard.py, cash_flow_charts.py, cash_flow_dashboard_ui.py   Its dashboard
├── cash_flow_comparison.py, cash_flow_comparison_charts.py, cash_flow_comparison_report.py,
│   cash_flow_comparison_ui.py   Year-over-year comparison, its charts and reports
├── cash_flow_csv.py, cash_flow_import.py, cash_flow_import_ui.py   CSV import: reading, preview, batches, rollback
├── cash_flow_documents.py   Bookings of bank statements and cash reports in the inbox, for the import
├── cash_flow_reports.py, cash_flow_reports_ui.py   Management cash-flow reports and their downloads
├── business_events.py, business_event_detection.py   Business deadlines: the events and finding them
├── business_rules.py      Legal deadlines: versioned rules with their sources
├── business_actions_ui.py   The Action center and reminder timeline
├── contracts.py, contract_reading.py   Contracts and policies: facts, versions; reading them
├── coverage_checks.py     Insurance clauses compared with policies: findings with citations
├── overlap_reviews.py     Possible overlaps marked as verified, no longer shown
├── contracts_ui.py        The Contracts & insurance page
├── business_form_specs.py, business_form_facts.py   Business forms: their fields; facts with sources
├── business_forms.py, business_forms_ui.py   Field states, checks, exports; the Business forms page
├── business_form_pdf.py   An uploaded blank form filled in (fillable or flat); the PDF the app makes
├── business_chat_tools.py   The assistant's tools and instructions in a business workspace
├── cash_flow_assistant.py, cash_flow_period_comparison.py,
│   cash_flow_assistant_tools.py   The assistant's cash flow tools, their routing and instructions
├── business_insights.py, business_dashboard_ui.py   The figures of the dashboard; the Dashboard page
├── business_export.py, business_export_ui.py   CSV, ZIP, and manifest for the tax adviser
├── schema_steps.py, schema_steps_more.py, schema_rollback.py   The schema versions, forward and back
├── shared_connections.py, sync_guard.py   One connection per database for a page run; syncs only after a write
├── prepared_text.py       The one text preparation for the AI: masked, cleaned, hashed passages
├── keyword_index.py       The full-text index of the passages and reciprocal rank fusion
├── account_data.py, your_data_ui.py   Download all data, delete the account or a workspace
├── pii_masking.py, name_recognition.py, given_names.py   Hiding personal data
├── prompt_injection.py    Protection against manipulation
├── memory_store.py, memory_ui.py   Long-term memory
├── checkpoint_store.py    The LangGraph checkpointer on the account's encrypted database
├── paused_answers.py      The chat around an answer waiting for a decision, kept across a restart
├── answer_drafts.py       The answer while the model writes it, in checked sentences
├── session_threads.py     The page's session on the threads the graph's steps run on
├── parallel_work.py       Model requests that do not depend on each other, sent at the same time
├── key_data_ui.py, form_filling.py, form_ui.py   Key data and Form assistant
├── calendar_*.py, holiday_api.py   Calendar, reminders, public holidays
├── tax_rules.py, tax_deductions.py, tax_store.py, tax_ui.py   Tax deductions
├── insurance_review.py    Insurance overview
├── insurance_renewals.py, insurance_renewals_ui.py   Insurance to renew, on the main page
├── knowledge_base.py      Reference notes search
├── conversation_store.py  Saved chats and exports
├── token_usage.py, usage_ui.py, usage_limit.py   Tokens, cost, and the daily limit
├── observability.py       Langfuse tracing
├── analytics.py, analytics_ui.py, analytics_charts.py   Analytics: figures, page, charts
├── rag_evaluation.py      The quality test: asks each question and scores it
├── evaluation_cases.py, evaluation_scoring.py, evaluation_judge.py   Its questions, local scores, LLM judge
├── evaluation_stability.py, evaluation_store.py, evaluation_ui.py   Its run-to-run spread, saved runs, tab
├── deepeval_check.py      The quality test cross-checked with DeepEval
├── feature_evaluation.py  Quality test of summaries, details, and the tax scan
├── business_dataset.py, business_dataset_truth.py   Synthetic business test dataset (15 documents) and its answer keys
├── business_dataset_export.py, business_dataset_check.py   Its checks, its export to evaluation/business_dataset/, the app cross-check
├── business_dataset_cash.py, business_dataset_cash_truth.py   Its cash history 2024–2026 and the answer keys of it
├── business_dataset_cash_check.py   The cash history run through the app and compared
├── app_settings.py, developer_access.py, developer_ui.py   Developer mode and settings
├── ai_errors.py, app_log.py   Error messages and the local JSON log
├── ai_events.py               Error counts per day and the threshold alert
├── languages.py, i18n.py  Languages and translations
├── help_ui.py, help_topics.py, first_steps_ui.py, pdf_unlock_ui.py   Help and its topic headings, first steps, PDF passwords
└── …                      Other pages and helpers
knowledge_base/            Reference notes (Markdown)
app_guide/guide.md         Help guide
docs/                      Visual guide, observability notes, LLM critique
locales/                   Translations, one file per language
evaluation/                Test questions, test-library details, DeepEval report
Synthetic documents/       Fake sample letters
Sample forms/              A blank official form
plugins/                   calculator.py, currency.py, and how to write one
tests/                     Automated tests
data/                      Local databases (not in Git)
```
