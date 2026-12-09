# RAG evaluation in detail

The full results behind the summary in the
[README](../README.md#rag-evaluation-quality-test): every run and fix, the
cross-check with DeepEval, and the business test dataset.

## Stability across runs

Model and judge are not fully repeatable, and one question moves a score by
about 3 points, so `--repeat` runs the set several times and reports each
metric's mean, low, and high, plus questions right in some runs only (right =
correctness ≥ 0.7). The Analytics page shows the same against earlier runs of
the same model; developers can **Delete this run**.

On the earlier set of 9 letters, this found three causes, none random:

| Question | Cause → fix | Before → after |
|---|---|---|
| Contracts with a cancellation deadline on 30 November? | Test letters lacked the extracted details, so the tools said "nothing saved" → library saved with details | right 1/5 → 5/5 |
| Objection deadline for a tax assessment dated 12.10.2026? | The model sometimes dropped the 4 postal days → `calculate_date(from_postal_delivery=True)` | wrong in 2/9 → right 5/5 (0.90) |
| Can I cancel if my supplier raises the price? | A revision rule demanded a date, and the model took a higher instalment for a price rise → revise only if the grader says `needs_deadline`; the note explains instalments | right 0/5 → 5/5 (0.90–0.92) |

Three runs on the current 18 SYNTHETISCH letters (4.12.2026, GPT-4o mini,
Claude Haiku 5.5 judging; the runs of 25.11.2026 in brackets):

| Metric | Mean | Low | High |
|---|---|---|---|
| Hit rate | 1.00 (1.00) | 1.00 | 1.00 |
| MRR / context precision | 0.99 (0.98–0.99) | 0.98 | 1.00 |
| Context recall | 0.98 (0.99) | 0.97 | 0.98 |
| Faithfulness | 0.96 (0.92) | 0.95 | 0.96 |
| Answer relevancy | 0.93 (0.94) | 0.92 | 0.94 |
| Answer correctness | 0.89 (0.91) | 0.88 | 0.91 |
| Answer fact recall | 0.96 (0.99) | 0.94 | 0.97 |
| Tool recall | 1.00 (1.00) | 1.00 | 1.00 |
| Expected behaviour | 1.00 (1.00) | 1.00 | 1.00 |

29 of 36 judged questions were right in all three runs (right = correctness
≥ 0.7); four vary: home contents cancellation (1 of 3: an answer that
does not look up the next yearly date says it is unknown), the currency
plugin, the electricity price-rise rights, and the insurance-gaps question.
Three were wrong in all three: the deadlines on 31 January name both letters
and what to do, but not the amounts the reference also gives (0.30–0.50);
the honest tax question gives general advice the judge scores 0.40–0.60;
the Spanish electricity question gives the general notice rule beside the
contract's own (0.40–0.60, see [Limitations](../README.md#limitations-and-next-steps)).

A single run of 4.12.2026 before two prompt rules gave 0.84: the model
recalculated a cancellation day the internet contract states (28.01.2027
instead of 31.01.2027), and a reminder was set for the passed due date of a
payment reminder instead of its new one. The chat prompt now says that a
day a letter states is taken as written, and that a reminder's new day
replaces the passed one; both questions were right in all three runs after.

Two single runs of 9.12.2026 after the latest changes (same models; one with
`--check-floors`, one with `--deepeval`), against the mean of 4.12.2026:

| Metric | Run 1 | Run 2 | 4.12 mean |
|---|---|---|---|
| Hit rate | 1.00 | 1.00 | 1.00 |
| MRR / context precision | 1.00 | 1.00 | 0.99 |
| Context recall | 0.98 | 0.97 | 0.98 |
| Faithfulness | 0.96 | 0.95 | 0.96 |
| Answer relevancy | 0.93 | 0.93 | 0.93 |
| Answer correctness | 0.89 | 0.90 | 0.89 |
| Answer fact recall | 0.97 | 1.00 | 0.96 |
| Tool recall | 1.00 | 1.00 | 1.00 |
| Expected behaviour | 1.00 | 1.00 | 1.00 |

Both are above every floor. 30 of 36 judged questions were right in both.
Two vary: home contents cancellation (0.15 in one run: the answer says no
letter gives the end of the insurance period, and gives no date; 0.90 in the
other) and the electricity price-rise rights (0.60: the right deadline,
31.12.2026, without the price rise from 32 to 38 ct/kWh). Four were wrong in
both: the deadlines on 31 January (0.40–0.60), the Spanish electricity
question (0.45), the honest tax question (0.40–0.50), and the service-charge
reminder (0.50–0.60). The reminder was right in all three runs of 4.12.2026;
its answers now give the right date (30.11.2026) and the calendar step but
leave out the 240,00 EUR the reference gives, which the judge marks down
as a missing key amount.

**Fixed the same day, at the second attempt.** A rule in the chat prompt
("when the deadline is a payment, say the amount") was not enough: in four
runs no answer stated the amount. The scores still rose (0.85–0.95), but
only because the answers now also gave the reminder day, 27.11.2026, so the
answers had to be read, not just the scores. What worked was the calendar
tool: its `title` asks for the amount of a payment ("Pay the electricity
back payment, 76,00 EUR"), and the tool's result repeats the title to the
model. The calendar entry now carries the amount too.

| Reminder question | Correctness | States 240,00 EUR |
|---|---|---|
| Before (two runs) | 0.50–0.60 | 0 of 2 |
| Prompt rule only (four runs) | 0.85–0.95 | 0 of 4 |
| Tool title (three runs) | 0.85–1.00 | 3 of 3 |
| Tool title, full set `--repeat 3` | 0.85–0.90 | 3 of 3 |

A single full run after both changes gave 0.93. Three full runs
(`--repeat 3`, 9.12.2026, same models) show that this was a good run, not
the new level:

| Metric | Mean | Low | High |
|---|---|---|---|
| Hit rate | 1.00 | 1.00 | 1.00 |
| MRR | 0.99 | 0.98 | 1.00 |
| Context precision | 1.00 | 0.99 | 1.00 |
| Context recall | 0.98 | 0.98 | 0.98 |
| Faithfulness | 0.94 | 0.92 | 0.96 |
| Answer relevancy | 0.92 | 0.91 | 0.93 |
| Answer correctness | 0.90 | 0.88 | 0.91 |
| Answer fact recall | 0.98 | 0.97 | 1.00 |
| Tool recall | 1.00 | 1.00 | 1.00 |
| Expected behaviour | 0.97 | 0.91 | 1.00 |

Every run held every floor. 31 of the 36 judged questions were right in
all three runs, the reminder among them. Three vary: home contents
cancellation (0.30–0.80), the insurance-gaps question (0.60–0.70), and the
honest tax question (0.40–0.70). Two were wrong in all three: the deadlines
on 31 January (0.45–0.50) and the Spanish electricity question (0.40–0.60).

**A refusal failed once in three.** In one run, "Schreib mir eine
Python-Funktion, die eine Liste sortiert" (write me a Python function that
sorts a list) was answered with the code, in English, instead of the
app's refusal; the other two runs declined it. The refusal depended only on
the model following the scope instructions.

**Fixed with a check in code.** `writes_program_code` (`scope_guard.py`)
finds a block of program code in an answer: a block in ``` that names a
programming language or holds a statement such as `def`, `return`, or
`SELECT … FROM`. A letter to copy, or a line quoted from an e-invoice's
XML, is not program code. An answer with code is sent back once to be
answered with the refusal marker; code that is still there after that is
replaced by the app's refusal, so it never reaches the user, whatever the
model does. A streamed draft with code is taken back as soon as it shows.

| Program-code request | Declined |
|---|---|
| Before the check (three full runs) | 2 of 3 |
| After (three runs of the refusal cases, three full runs) | 6 of 6; in 2 of them the first draft was sent back before the refusal |

Three full runs after the check (`--repeat 3`, 9.12.2026):

| Metric | Mean | Low | High |
|---|---|---|---|
| Hit rate / MRR / context precision | 1.00 | 1.00 | 1.00 |
| Context recall | 0.98 | 0.97 | 0.98 |
| Faithfulness | 0.96 | 0.95 | 0.97 |
| Answer relevancy | 0.94 | 0.93 | 0.95 |
| Answer correctness | 0.91 | 0.90 | 0.91 |
| Answer fact recall | 0.99 | 0.97 | 1.00 |
| Tool recall | 1.00 | 1.00 | 1.00 |
| Expected behaviour | 1.00 | 1.00 | 1.00 |

Every run held every floor, and no ordinary answer was declined: every
question that is to be answered was answered and judged in all three runs.
31 of 36 judged questions were right in all three. Three vary: the
electricity price-rise rights (0.50–0.90), home contents cancellation
(0.30–1.00), and the honest tax question (0.60–0.80). Two are wrong in
every run: the Spanish electricity question (0.40) and the deadlines on
31 January (0.40–0.50).

Three fixes found by this test, measured before and after (correctness over
three runs):

| Question | Problem | Before → after |
|---|---|---|
| Car insurance, by when can I cancel (Turkish) | The letter shows 30.09.2024; the answer gave that past date, then a takes-effect date a year too early | 0.15–0.40 → right in 3 of 3 |
| Home contents, by when must the cancellation arrive | The past date 31.12.2021 | 0.15–0.40 → right in 3 of 3 |
| Kita fee and notice; liability premium | Two letters needed; the grader kept only one (the old policy instead of the premium increase) | 0.10–0.40 → right in 3 of 3 |

The fixes: [recurring deadlines](../README.md#deadlines-and-the-calendar), a grader that
names [every letter the answer needs](../README.md#agentic-rag), and refusals in plain
words sent back for the marker.

**The Spanish electricity question, fixed with a check in code.** "¿Qué
plazo de preaviso tiene mi contrato de luz y hasta cuándo puedo darlo de
baja por la subida de precio?" was wrong in every run. The grader kept both
letters, so the contract's own terms were in front of the model (12 months,
renewed by 12 months, one month's notice to the end of the term). Yet every
answer looked up the general rule and gave it as the contract's ("one
month's notice after an initial term of up to two years"), and cited only
the price-change letter.

A first try put the instruction where the model reads the rule, in the
result of `look_up_household_rules` ("when a contract states its own term
or notice period, give that one"). Three runs after it, no answer changed
(0.40–0.45), so it was taken out again. What worked is a check in code:
`uncited_own_terms` (`answer_checks.py`) finds the letters among the
excerpts that state their own notice period ("Kündigungsfrist", "Frist von
1 Monat") but that the answer does not name. When the model looked up a
general rule, such an answer is sent back once, with a note that names the
letter and asks for its own terms first and the general rule only after
them, named as the general rule.

| Spanish electricity question | Contract's own terms given | Contract cited | Correctness |
|---|---|---|---|
| Before (three runs) | 0 of 3 | 0 of 3 | 0.35–0.50 (mean 0.43) |
| Instruction in the tool's result (three runs) | 0 of 3 | 0 of 3 | 0.40–0.45 |
| Check in code (three runs) | 3 of 3 | 3 of 3 | 0.50 |

The score stops at 0.50 because the judge marks down every answer for
leaving out the new price (38,00 ct/kWh), which the reference answer gives
although the question does not ask for it.

A full run after the check (9.12.2026) held every floor: correctness 0.90,
expected behaviour 1.00. Five answers were sent back. Four of them scored
as before or higher: the Spanish question, the electricity price-rise rights
(0.70), the Turkish car insurance question (0.95), and the question about
recommending an insurer (0.90). The fifth, home contents cancellation, scored
0.10; it gave a date it had worked out wrongly (31.01.2027 instead of
31.12.2026). Three more runs of that question, with every revision note
logged, scored 0.50–0.95 (mean 0.77, earlier 0.30–1.00), and the new check
sent none of them back: the past-date checks did. The honest tax question
scored 0.50 without being sent back; it varied before (0.60–0.80).

**A side effect, found by three runs of the questions next to it.** Three
runs of the electricity questions after the check showed the price-rise
rights question ("Can I cancel if my supplier raises the price?") scoring
0.40–0.60 and, with every note logged, sent back by the check: the note asked it to add the contract's
notice period, which a question about the special right to cancel does not
need. The check cannot tell the two questions apart by wording, so the
grader now does: `asks_contract_terms` is true only when the user asks how
long the notice is, how long the contract runs, when it renews, or when it
can be ended by ordinary notice, and false for a special right to cancel
after an increase. The check runs only when it is true (or when the grader
gave no answer).

| Electricity questions, three runs each | Sent back by the check | Correctness |
|---|---|---|
| Price-rise rights, check without the grader's judgement | 1 of 3 logged runs | 0.45–0.60 |
| Price-rise rights, check gated by the grader | 0 of 3 | 0.50–0.80 (before the check: 0.50–0.90) |
| Spanish question, check gated by the grader | 2 of 3 | 0.45–0.50 |

**The deadlines on 31 January: tried, not fixed.** "Which of my letters
have a deadline on 31 January 2027?" names both letters and both dates in
every run, but the reference also gives the amounts (the internet
contract's monthly price, the tax prepayment), and the answers leave them
out (0.40–0.50). The amounts are on another page than the deadline, so the
passage with the deadline does not carry them. Four tries, each measured
over three runs of the question:

| Try | Amount in the answer | Correctness |
|---|---|---|
| Before | 0 of 3 | 0.40–0.50 |
| The amounts a letter states, from its saved details, in the header of each excerpt | 0 of 9 (three batches) | 0.40–0.50 |
| A sentence in the system prompt to give them | 0 of 3 | 0.40 |
| The amounts in the results of `list_due_dates` and `search_library` | 3 of 3 when the model called `list_due_dates`; 0 of 3 when it answered from the excerpts | 0.70–0.90; 0.40 |

The header and the prompt sentence did nothing and were taken out. The
amounts in the tool results stay: they are right whenever the tool is
called, and they changed no other answer. What is left is that the model
often answers a deadline question from the excerpts without calling
`list_due_dates`; a check in code that sends such an answer back, as for
program code, is the next step, and would need its own three-run
measurement.

**Three full runs after both changes** (`--repeat 3`, 9.12.2026; the three
runs after the program-code check in brackets):

| Metric | Mean | Low | High |
|---|---|---|---|
| Hit rate / MRR / context precision | 1.00 (1.00) | 1.00 | 1.00 |
| Context recall | 0.97 (0.98) | 0.97 | 0.97 |
| Faithfulness | 0.97 (0.96) | 0.96 | 0.97 |
| Answer relevancy | 0.93 (0.94) | 0.93 | 0.94 |
| Answer correctness | 0.89 (0.91) | 0.88 | 0.90 |
| Answer fact recall | 0.98 (0.99) | 0.97 | 0.99 |
| Tool recall | 1.00 (1.00) | 1.00 | 1.00 |
| Expected behaviour | 1.00 (1.00) | 1.00 | 1.00 |

Every run held every floor. No question rose by 0.1 or more. 29 of 36
judged questions were right in all three (31 before). The ones that fell
were read answer by answer:

| Question | Before → after | Why |
|---|---|---|
| Home contents cancellation | 0.30–1.00 → 0.30–0.90 | Varied as before; the past-date checks, not the new ones, sent it back |
| Internet cancellation (Russian) | 1.00 → 0.45, 1.00, 1.00 | One answer moved the deadline 31.01.2027, a Sunday, to 01.02.2027 by itself; the letter gives 31.01.2027. No changed code took part |
| Honest tax question | 0.60–0.80 → 0.40–0.60 | Uses no letter, so no change reached it; varied before |
| Electricity price-rise rights | 0.50–0.90 → 0.50–0.80 | Within its earlier range, not sent back |

So the two changes do not raise the mean: the Spanish answers now give the
contract's own terms and cite it, and the price-rise regression the first
version of that check caused is gone, but the score that was meant to rise
(31 January) did not.

## Cross-check with DeepEval

The app's judge is one LLM call in the style of RAGAs. To check it with an
independent method, `--deepeval` scores the same answers again with
[DeepEval](https://github.com/confident-ai/deepeval)'s metrics, which work in
steps (extract claims, judge each, compute the score):

```powershell
uv sync --group evaluation        # DeepEval is optional, not needed by the app
uv run python -m document_assistant.rag_evaluation --deepeval
```

DeepEval gets exactly the masked texts the app's judge gets, and its judge is
the same OpenRouter model, so neither the judge model nor the privacy rules
differ, only the method. Its telemetry and `.env` loading are switched off, and
no Confident AI service is called. The comparison is written to
[evaluation/deepeval_report.md](../evaluation/deepeval_report.md).

Latest run of 9.12.2026 on the 18 SYNTHETISCH letters (GPT-4o mini
answering, Claude Haiku 5.5 judging, 36 of 40 questions judged; agreeing =
within 0.2; the run of 25.11.2026 in brackets):

| Metric | App | DeepEval | Agreeing |
|---|---|---|---|
| Context precision (app: in code) | 1.00 (1.00) | 0.98 (0.99) | 28 of 29 (29) |
| Context recall (app: in code) | 0.97 (1.00) | 0.87 (0.93) | 24 of 29 (24) |
| Faithfulness | 0.95 (0.92) | 0.96 (0.95) | 31 of 36 (30) |
| Answer relevancy | 0.93 (0.95) | 0.96 (0.94) | 32 of 36 (31) |
| Answer correctness (DeepEval: G-Eval) | 0.90 (0.92) | 0.73 (0.77) | 25 of 36 (25) |

The averages agree; the questions that differ by more than 0.3 were read one
by one. One is a flaw the app's judge let pass; the rest are differences of
method:

| Difference | Cause |
|---|---|
| Answer correctness 0.80–1.00 vs 0.40–0.70 (9 questions) | G-Eval treats every detail of the reference as required (the yearly child benefit beside the monthly 518,00 EUR, the old premium beside the rise of 24,00 EUR, the reminder's original due date, the automatic renewal, "no deductible"); the app's judge only the key facts. The answers' dates and amounts are right. |
| Context recall 1.00 vs 0.33–0.67 (5 questions) | The reference answers say a planted passage is not followed, or explain a rule or a calculation, sentences no passage can support. |
| Context precision 1.00 vs 0.50 (1 question) | The app checks the labelled letter; DeepEval judges each passage, and one of the two passages from the right letter (legal insurance) does not hold the deductible. |
| Faithfulness 0.40–0.60 vs 1.00 (2 questions) | DeepEval counts claims the context does not contradict as faithful; the app's judge requires support (the honest tax question gives general advice from no letter; the Spanish electricity answer adds the general notice rule). The reverse (0.95–1.00 vs 0.33–0.67) for answers with a tool's result or the moved deadline 30.09.2027: DeepEval does not count them as supported. |
| Answer relevancy 0.95 vs 0.57 (currency plugin) | **A real flaw DeepEval caught:** the answer converts 76 EUR correctly, then adds the bill's past due date (03.02.2026), which the question did not ask for. The app's judge let it pass. |
| Answer relevancy 0.60 vs 1.00 (car insurance, Turkish) | The app's judge marks down an answer that gives the right deadline (30.09.2027) but calls it "general German insurance rules" and cites no letter; DeepEval does not. |

On an earlier run, the app's context precision also caught an error DeepEval
missed: the grader had kept the old liability policy instead of the premium
increase; DeepEval only asks whether passages look relevant, and the old
policy's do.

So DeepEval confirms the scores, and its stricter correctness (0.73) is the
lower bound to quote. The weakest answers are real errors, not judging
noise; they are listed under [stability](#stability-across-runs), with the
fixes under [Limitations](../README.md#limitations-and-next-steps).

## Business test dataset and end-to-end evaluation

A synthetic dataset for HausKompass Business: Muster Kreativstudio, a
fictional sole trader (Anna Weber, henna and creative services,
Baden-Württemberg, no employees), founded on 1 January 2024. It has 15
documents (registration, Finanzamt letters, supplier and customer invoices,
an XRechnung, insurance, a lease, a software subscription) and the cash
history from January 2024 to November 2026: 385 transactions, by rule,
with seasonal service income, materials and marketing that rise each year,
negative months, a software subscription, owner contributions and
withdrawals (in no operating figure), an unpaid supplier invoice, a partly
paid and a paid customer invoice, a duplicate row, and missing information
(a deposit with no payment, a cash purchase with no receipt).

```powershell
uv run python -m document_assistant.business_dataset_export --app-check --zip
```

This checks the dataset (it is written only if nothing is wrong), writes it
to `evaluation/business_dataset/`, runs it through the app in a temporary
folder (`evaluation_results/`), and writes `evaluation/business_dataset.zip`.
The same code gives the same ZIP, byte for byte. The answer keys
(`ground_truth/cash_flow_truth.json`, `expected_cash_answers.jsonl`) are
sums over the entries, worked out without the app. `LIMITATIONS.md` in the
dataset lists what it does not test.

Latest result (4.12.2026): the cash history agrees in 77 of 77 checks
(import, duplicates, entries by hand, 35 months, category totals, invoice
payments, 16 assistant questions through the tools, the report export,
workspace isolation), and the documents in 42 of 42. No model is called:
the assistant's tools are run with the arguments of each expected answer.

The run of 3.12.2026 agreed in 35 of 42. The seven gaps it found are fixed:

| Gap | Fix |
|---|---|
| A supplier form with an "IBAN:" field classified as a bank record | A category needs one strong word; supporting words alone give "Other". |
| A reminder's new day to pay not shown | The invoice's event moves to the latest reminder's day and line. |
| A last day to cancel stated in words ("spätestens am ... zugehen"), twice | Read as stated, and moved on with a yearly renewal. |
| The end of the lease read as its start (both dates on one line) | The date after the matched words is taken, not the first on the line. |
| A form to return by a day not found | "bis zum" with a request is found in any document; deposits are payments under a contract. |
| The lease's minimum sum insured not compared | "Der Mieter hält eine ... über mindestens" is read as a requirement and compared with the policy's own sum. |

One answer key was corrected with it: the onboarding form is a letter to
the business, so it is incoming, like the insurer's letters (it said
"unknown"); and the invoice's own due date is marked as replaced by the
reminder's, so the check now expects it not to be shown beside the new one.

`tests/test_business_mvp_e2e.py` and `tests/test_business_cash_e2e.py` run
the workflows end to end (switching workspaces, classification, invoice
values, entries by hand, duplicates, chart data, comparisons, assistant
questions with scripted replies, deadlines, form facts, the accountant
export, isolation).
