# Remaining limitations of the HausKompass Business test dataset

Synthetic data for testing. Not legal, tax, or accounting advice; no certification of any kind.

## The dataset

- One fictional business (a sole trader under the small-business rule, no employees, EUR only).
  No VAT returns, payroll, loans, foreign currency, bank fees, or refunds.
- The cash history is made by rules (business_dataset_cash.py): seasonal, but smoother than a
  real business. No opening balance is set, so no closing balance is tested.
- The CSV files have one bank-like layout (semicolon, German dates and amounts). Other bank
  exports (MT940, CAMT, other column names) are not covered.
- Only two customer invoices have payments in the history; the other service income has no
  invoice documents behind it, as for takings in cash. Monthly materials are paid without
  invoice documents; the two supplier invoices of the documents stay unpaid.
- The lease deposit is missing on purpose; no case tests a payment that turns up later.

## The evaluation

- The chat model is not run. Each cash question is checked by calling the assistant's tool with
  the arguments of the expected answer. Whether a model picks that tool and those arguments, and
  how it words the answer, is checked only with scripted replies in the end-to-end tests.
- The embeddings are word counts, not a model; search quality is not measured.
- The sign-in (OpenID Connect) is stood in for by a named identity.
- Charts are checked through the data they are drawn from, not as pictures.
- The report PDFs are checked for being reproducible and for their manifest, not for layout.
- Deadline reminders are checked as the deadlines the app finds in the documents; no reminder
  is sent (the app sends no e-mail or push message).
- The evaluation runs on one computer with SQLite; it is not a load or concurrency test.
