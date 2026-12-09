# Project history: Sprint 2 to Sprint 3

Moved here from the [README](../README.md), which has a short summary.


How the app grew in Sprint 3, before the capstone; the numbers are those of
that time (today: [Capstone scope](../README.md#capstone-scope)).

Sprint 2 was a single-user app: it read and explained letters, answered
questions with four tools, kept a calendar, and ran an 18-question quality
test, with labelled-name masking and an unencrypted local database. Sprint 3
adds the following.

**New features for users**

| Feature | Sprint 2 | Sprint 3 |
|---|---|---|
| [Tax deductions](../README.md#tax-deductions) | – | Scans saved letters for deductible costs, checks each against the letter, totals accepted items per year, CSV export |
| [Key data](../README.md#document-details-key-data-and-forms) | – | A key data card per letter, and a page with everyone's names, addresses, and IDs, grouped by person |
| [Form assistant](../README.md#document-details-key-data-and-forms) | – | Explains a form's fields, prefills them locally from saved letters, downloads the filled-in PDF |
| [Insurance help](../README.md#insurance-help) | – | **Review my insurance**: policies, missing cover, deadlines, where to compare |
| [Long-term memory](../README.md#memory) | – | Remembers facts you approve, across conversations |
| [Calendar from the chat](../README.md#asking-questions) | – | The assistant suggests an entry and waits for your click |
| [Your data](../README.md#downloading-or-deleting-all-your-data) | – | Download everything as one zip, or delete the account |
| [Help while you work](../README.md#the-pages) | Help page | **Ask the guide** on every page, and **First steps** for new accounts |
| Documents | Scanned PDFs not read; protected PDFs rejected | Local OCR for scanned PDFs; a password prompt |
| Error messages | The service's raw error | One clear sentence per kind of AI failure |

**Accounts, privacy, and safety**

| Area | Sprint 2 | Sprint 3 |
|---|---|---|
| [Accounts](../README.md#signing-in) | One user, no sign-in | Google sign-in (OIDC), a separate database per account, an allow-list, an optional demo |
| [Storage](../README.md#encryption-at-rest) | Plain SQLite | SQLCipher (AES-256) with a key per account; the app does not start without it |
| [Name masking](../README.md#hiding-personal-data) | Names after a label only | Plus two local spaCy NER models, about 840 given names, and the names in your own letters |
| [Prompt injection](../README.md#protection-against-manipulation-prompt-injection) | Wording rules | Plus removing text that addresses an AI, and the grader dropping passages that instruct |
| [Misuse](../README.md#protection-against-misuse) | – | Declines off-topic and dishonest requests; a daily limit of AI requests per account |

**How it works inside**

| Area | Sprint 2 | Sprint 3 |
|---|---|---|
| Answer pipeline | A hand-written tool loop | A [LangGraph graph](../README.md#asking-questions) with check and revise steps, drawn live next to the chat |
| Retrieval | Plain RAG | [Agentic RAG](../README.md#agentic-rag): passages graded, a second search when a saved letter was missed |
| [Tools](../README.md#tools-and-plugins) | 4 built in | 8 built in (working days via a public-holiday API, insurance review, calendar, memory) plus 2 plugins; switchable per account |
| Citations | Missing ones warned about | Added automatically where traceable (warnings 29 % → 0 %) |
| [Modes](../README.md#user-mode-and-developer-mode) | Everything shown to everyone; model menu in the sidebar | User mode, and a developer mode with the [Developer settings](../README.md#developer-settings) page (model, prompt style, model settings), Tools, and Workflow pages |
| [Tokens and cost](../README.md#tokens-and-cost) | Not shown | Every model call counted, shown per answer, in the sidebar, and on Analytics |
| [Observability](../README.md#observability-langfuse) | – | Optional Langfuse tracing of masked text |
| [Quality test](../README.md#rag-evaluation-quality-test) | 18 questions, 8 metrics | 40 questions, 10 metrics (tool recall, expected behaviour), plain-vs-agentic comparison, `--repeat` stability report, [DeepEval cross-check](../README.md#cross-check-with-deepeval) |
| Tests | 123 | 486 |
| [Review](../README.md#review-by-another-llm) | – | Reviewed by another LLM; findings checked against the code |

Of Sprint 2's "Next" limitations, name masking, cost visibility, and
cross-language retrieval were addressed, and sign-in, per-user libraries, and
encryption from its "Later" list.
