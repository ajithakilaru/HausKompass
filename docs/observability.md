# Observability with Langfuse

The app's own figures (tokens and cost, the Analytics page) say how much
was used. They do not show *what* a model was asked in a given step, or
which step of an answer was slow. For that the app sends traces to
[Langfuse](https://langfuse.com), an open-source LLM observability tool
(`observability.py`).

It is **off** until you set two keys in `.env` and restart:

```text
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
# The EU cloud by default; name your own server to self-host:
# LANGFUSE_BASE_URL=https://cloud.langfuse.com
# Keep traces from development apart from real use:
# LANGFUSE_TRACING_ENVIRONMENT=development
```

The keys come from a project at cloud.langfuse.com or from a Langfuse
server you host yourself. The [Developer settings](../README.md#developer-settings)
page shows whether tracing is on and where it sends.

## What a trace looks like

The tracing was built with the
[Langfuse agent skill](https://github.com/langfuse/skills) and follows
Langfuse's guide "What does a good trace look like?". One piece of AI work
is one trace, named after what it does:

```text
answer-question                      agent       the question in, the answer out
└─ run-answer-graph                  chain       the LangGraph graph
   ├─ retrieve
   │  └─ search-documents            retriever   the query in, the passages out
   ├─ grade
   │  └─ grade-passages              generation  model, tokens, cost
   ├─ search_again
   │  └─ search-documents            retriever
   ├─ model
   │  └─ generate-answer             generation  one per model call
   ├─ tools
   │  └─ calculate_date, ...         tool        arguments in, result out
   └─ check, revise
```

| Trace | When | Model calls inside |
|---|---|---|
| `answer-question` | Every chat answer | `grade-passages`, `generate-answer`, `generate-final-answer` |
| `analyze-document` | An upload | `summarize-document`, `classify-document`, `extract-document-details`, `suggest-category` |
| `read-form-fields` | A form | `name-form-fields` |
| `scan-tax-deductions` | A document in the tax scan | `find-tax-items` |
| `read-key-data` | Key data read again | `classify-document`, `extract-document-details` |
| `answer-guide-question` | A question to the guide | `generate-guide-answer` |
| `evaluate-case` | A question of the RAG evaluation | the answer graph, then `judge-answer` |

| Practice from the guide | How the app follows it |
|---|---|
| One trace per unit of work | A chat turn, an upload, a scan, a test question are each one trace (`trace_work`, `traced`) |
| Stable names, verb first, nothing dynamic | `answer-question`, not the question or a case number; the case of an evaluation is metadata. A model call is named after what it does (`named()`), never after the model, so names survive a change of model |
| Meaningful input and output on the root | The masked question and the masked answer, not the graph's state |
| The right observation types | The root is an `agent`, a search a `retriever`, a model call a `generation`, a tool call a `tool` |
| No noise | The functions that only pick the next graph step are not exported, and the steps of the graph name the system prompt instead of repeating it (about 14,000 characters less per step) |
| Model, tokens, and cost on generations | Langfuse prices models it knows; for the others the cost OpenRouter reports for the call is passed on |
| Sessions and users | The session is the conversation, so its turns can be replayed in order; the account is `account-` plus a hash |
| Human in the loop | An answer that pauses for your click ends its trace with "Paused"; what follows your decision is a trace of its own in the same session |
| Metadata and tags | `feature` (`library-chat`, `document-chat`), `language`, the path through the graph, the tools called; tags `chat`, `document`, `form`, `tax`, `key-data`, `guide`, `evaluation` |
| Environments | Evaluation runs are in the environment `evaluation`, so test questions stay out of the figures of real use |
| Scores | The app's checks on every chat answer (`date-warning`, `missing-citation`, `withheld`, `declined`, `revised`) and the metrics of every evaluation question (`faithfulness`, `answer-correctness`, `hit-rate`, ...) |
| Flush in scripts | The evaluation command sends what is waiting before it ends |

## Privacy

Traces leave your computer when this is on:

- **Only what the AI model itself receives is recorded:** masked text, with
  placeholders such as `[NAME_1]`. The real values never enter a prompt, so
  they cannot enter a trace of it.
- **A second net at export.** Every span passes the rule-based masking
  again before it is sent (`redact_spans`): IBANs, phone numbers, addresses,
  and labelled names are replaced even if a later change traced something
  unmasked. A test feeds an unmasked passage in on purpose and checks that
  it does not come out. Names without a label are not caught by this net.
- **No e-mail address.** An account is a hash of its sign-in ID.
- **Tracing can never stop an answer.** If Langfuse cannot be set up or
  reached, the error is logged and the app goes on without traces.

Why Langfuse and not LangSmith: both trace LangChain and LangGraph through
a callback. Langfuse is open source and can run on your own server, and its
cloud has an EU region, which suits an app for private letters in Germany.

## How it was checked

As the skill asks, the traces were not judged from the code but from
Langfuse: the app ran against a real Langfuse project (chat answers in a
browser, a document analysis, a guide question, an evaluation question),
the traces were fetched back with the Langfuse CLI and audited against the
guide, and what the audit found was fixed and run again, three times:

| Found in the real traces | Fix |
|---|---|
| The root showed the whole graph state as input and output | A root observation with the question and the answer |
| Calls with a schema appeared as "ChatOpenAI", with parser steps around them | The model is named before the schema is bound; the grader asks for its schema in one call |
| The Claude judge call had no cost | The cost OpenRouter reports is passed on |
| Every graph step repeated the system prompt | The steps name it; the model call holds it |
| The second half of a paused answer hung on a parent that did not exist | Two traces in one session, as the guide advises for human-in-the-loop steps |
| A cost such as 0.0012 was redacted as a phone number | Digits after a decimal point are left alone |

The tests collect spans in memory instead of sending them and check the
same shape: the tree, the types, the names, the root's input and output,
the session and the account on every step, and that no personal data is in
any span.

A tax scan, key data read again, a form, and a library search were also
run against the real project: each is one trace with its named model
calls. Every embedding call is an `embedding` observation (`embed-query`,
`embed-passages`) with the model and its number of tokens; the query is
recorded as it was embedded, masked, and several texts as their number and
size. When the evaluation runs from the Analytics page, the judge's calls
are part of each case's trace, as they are from the terminal. In the app,
a line in the sidebar tells everyone when tracing is on.

Not covered: model "thinking" is not recorded, because the app does not
switch reasoning on for any model, and there is no thumbs-up or thumbs-down
in the chat yet that could be sent as a user-feedback score.
