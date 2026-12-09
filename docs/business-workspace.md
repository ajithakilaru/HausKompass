# Business workspace

The pages of a business workspace in detail. What a workspace is, and how
workspaces are kept apart, is in the
[README](../README.md#personal-and-business-workspaces).

## Profile & inbox

The business profile and the inbox are one page, **Profile & inbox**
(`business_home_ui.py`), with a tab each: the inbox tells incoming from
outgoing documents by comparing their parties with the profile. The page opens
on the profile until one is saved, then on the inbox. The tabs rerun on a
switch and only the open one is drawn, so the profile does not wait for the
inbox to be read.

## Business profile

A business workspace asks for its profile first (`business_profile.py`,
`business_profile_ui.py`); afterwards it is on the **Business profile** tab of
**Profile & inbox**.
It is for a German Einzelunternehmen with at most five employees.

| Entry | Needed | Checked for |
|---|---|---|
| Legal form | fixed: Einzelunternehmen | – |
| Type of business: Gewerbetreibender or Freiberufler | yes | one of the two |
| Owner's full name, street, postal code, city, activity | yes | not empty; 5-digit postal code |
| Business or trading name | no | – |
| Business start date | no (empty = not known) | a real date from 1900 on |
| Kleinunternehmerregelung (§ 19 UStG): yes / no / I don't know | yes | one of the three |
| VAT ID (USt-IdNr.) | no | `DE` + 9 digits and the check digit |
| Tax number (Steuernummer) | no | 10, 11, or 13 digits |
| Business e-mail, phone | no | form of an address; at least 6 digits |
| Number of employees | yes | whole number, 0 to 5 |
| Gewerbetreibender only: trade registered on, entered in the commercial register (yes / no / I don't know) | no | a real date; one of the three |
| Freiberufler only: professional chamber | no | – |

- **Only what applies is asked.** The form asks for the type of business first
  and then shows the entries of that type. Entries of the other type are not
  kept when the profile is saved.
- **Three separate entries.** Legal form, type of business, and the VAT
  arrangement are stored side by side; none is worked out from another, and a
  VAT ID is kept whatever the VAT arrangement is.
- **Nothing is verified.** The checks are about form only and run in code; no
  number is looked up anywhere and no model is asked. The page says that the
  entries are the user's own, and `model_context()` hands them on under the
  heading "entered by the user; not officially verified".
- **History.** Every save that changes something is a new version; the page
  lists the versions with what changed from one to the next.
- **Supporting documents.** A saved document of the same workspace can be
  linked to an entry (for example the Gewerbeanmeldung to the type of
  business). A link supports an entry, it does not prove it; a document of
  another workspace cannot be linked.
- **Filled from the business documents on request.** "Use data from my
  business documents" reads nothing until "Fill in from my business
  documents" is clicked. It then reads the documents of the open business
  workspace, never the Personal workspace. From the Gewerbeanmeldung (as a
  letter with "Label: value" lines or as the GewA 1 form, whose numbered
  fields have the value on the line below) it takes the type of business,
  the owner's name, the trading name, the address of the premises, the
  activity and its start, the date of registration, the commercial register,
  and the phone and e-mail of the form's own fields, never the office's
  letterhead; a Gewerbeummeldung gives the new address of the premises. A
  letter of the tax office gives the tax number; the invoices the business
  wrote give the trading name, VAT ID, tax number, and the small-business
  rule. Only invoices whose direction is known to be outgoing count, so a
  supplier's VAT ID is never taken. A value from a confirmed document wins,
  then the one of the newest document. Blank forms are skipped. Entries
  already made are kept, the notice names the document of each value, and
  nothing is saved before "Save business profile".
- **Documents saved on the Documents page count too.** A document saved
  there in a business workspace is classified as an Inbox upload is, so
  the profile, the forms, Invoices, and the Action center see it.
  Documents saved there before this existed are classified once when the
  workspace is opened. The reading is the app's own; no AI model is used.
- **Storage.** The profile is in the workspace's encrypted database, so it is
  not readable from Personal or from another workspace, and it is part of the
  download in that workspace's folder. `sensitive_values()` lists the entries
  that identify the owner or the business, for masking before a model call.
- **Demo.** In the demo account, "Fill in a fictional example" fills the form
  with a made-up Einzelunternehmen (an example name, a town that does not
  exist, an `.example` address) and marks the profile as fictional.

For later modules the profile offers `load_profile()`, `model_context()`
(what a prompt may say, with nothing that identifies the business), and
`sensitive_values()`. Document classification, invoice extraction, form
filling, and the assistant do not use them yet.

## Business document inbox

The **Inbox** tab of a business workspace (`business_inbox_ui.py`) takes PDF,
JPG, PNG, EML, and XML files, several at once. Reading, storage, and search
are the app's own: PDF text and text recognition, the encrypted library, and
the search vectors. What is new is in four small modules:

| Module | Does |
|---|---|
| `business_intake.py` | Reads each format into a PDF and its text, and saves the document |
| `business_classifier.py` | Category, direction, and the values, by rules in code |
| `einvoice.py` | Reads XRechnung and ZUGFeRD / Factur-X (UBL and CII syntax) |
| `business_documents.py` | The business row of a document: category, direction, confidence, review status, values, uploaded file, invoice XML |

**Categories:** business registration, tax office letter, supplier invoice,
customer invoice, e-invoice, bank record, payment advice, receipt, or cash
report, commercial rental agreement,
business liability insurance, commercial property insurance, supplier or
customer contract, subscription or
utility agreement, chamber or authority correspondence, payment reminder or
credit note, and "other".

**Payment advice, receipt, or cash report.** Such a record names the invoice
it pays ("Rechnung MKS-2026-041", "Rechnungsdatum"), so its words look like
an invoice's. Its title decides first (`record_category`): the file name, or
a line near the top, before the salutation, that starts with "Zahlungsavis",
"Quittung", "Kassenbericht", "Kassenbuch", "Zahlungsbestätigung", "payment
advice", or "receipt" makes it a payment record, and one that starts with
"Kontoauszug" a bank record. A title that also says "Rechnung" ("Rechnung /
Quittung" of a cash sale) stays an invoice, and a checklist in a letter
that lists a "Kassenbericht" does not count. A payment record is no invoice
and is not in the Invoices page or its totals; like a bank record it is
offered as evidence of a payment, read for the bookings of the Cash flow
import, and exported for the tax adviser. Documents read as invoices before
are moved once a session (`records_out_of_invoices`), unless a person put
them among the invoices or payments of them are recorded; the reason is
noted with the document.

**A letter that asks for documents.** A tax adviser's request lists the
documents to send ("Gutschrift ... zur Rechnung", "Gewerbemietvertrag"), and
their words would make it a credit note or a lease. The lines after "folgende
Unterlagen", "Checkliste", or "Bitte reichen Sie ... ein" are left out of the
words that decide the category (`without_listed_documents`), up to a line
such as "Frist", "Bitte", or "Mit freundlichen Grüßen", at most 40 lines; the
deadline in the letter is still found. A letter that names "Finanzamt" only in
its text is not the tax office's own: a line that starts with "Finanzamt", its
letterhead or signature, counts five times as much as the word in a sentence.

**No model classifies or extracts.** The category comes from weighted words
typical of each kind of document; the confidence (0 to 1) says how clearly
they point to one category rather than a rival. An e-invoice is recognised by
its XML and gets confidence 1. Values are read only from lines that name them
("Rechnungsnummer: ...", "zahlbar bis ..."); an amount without a name is left
out. Each value keeps its page and line, and the page shows a "Source" link
that opens the document there.

**Direction.** Letters of authorities, the tax office, and banks are incoming.
Otherwise the sender and recipient are compared with the business profile: a
document addressed to the business is incoming, one it issued is outgoing. An
invoice is a customer invoice when outgoing, else a supplier invoice. For an
e-invoice the seller and buyer (VAT ID or name) decide; for an e-mail, the
business e-mail address of the profile.

**Review status.** "Classified automatically" needs confidence of at least
0.6, a known direction, and both parties found; anything else is "Needs
review" and flagged in the list. Setting category and direction and clicking
**Confirm** makes it "Confirmed by you"; a person's decision replaces the
rules'. The reasons are shown with each document, in English.

**The list.** The documents that pass the filters and the search are listed
by category, in the order of the categories above: a heading "Category:
Supplier invoice", then the documents of that category, each a panel titled
with its file name, direction, business partner (the sender of an incoming
document, the recipient of an outgoing one, without its address and cut to 40
characters), and first stated date. A panel holds every value with its source,
the correction, the downloads, and delete. A category without documents has
no heading.

**What is kept.** A PDF is saved as it is. For a photo or an e-mail the
uploaded file is kept beside the PDF made of it; the XML of a structured
invoice is kept byte for byte, also when it came inside a ZUGFeRD PDF. Both
can be downloaded from the inbox and are in the data download
(`documents/originals/`, `documents/invoice-xml/`). A document is identified
by the SHA-256 hash of the uploaded bytes, so the same file is reported as
already there and not stored twice.

**E-invoices** are read, not validated: the values come from the elements the
standard EN 16931 names, and the one check is arithmetic (net plus tax must be
the total; if not, the invoice says so and needs review). XML with a document
type definition is refused before parsing, in UTF-8, UTF-16, and UTF-32
alike (the text is read in each), so no entity is expanded and
nothing external is fetched; that is why the standard library's parser is used
and no dependency was added.

**Filters and search.** By category, direction, and review status; the search
box looks at file names, parties, references, dates, and amounts, and, with
the AI service configured, also by meaning, and by numbers exactly, in the text of the
documents (the existing library search). Only masked text is sent to be
embedded.

**Limits.** Keyword rules are wrong sometimes; that is what the review status
is for. They know German business letters, not other layouts or languages.
Contracts have no address block, so their parties and direction stay open
until a person sets them. Sender and recipient are names only; values cannot
be edited, only category and direction. Attachments of an e-mail are named but
not read. Password-protected PDFs are not accepted here. The assistant does
not use the business metadata yet.

## Invoices

The **Invoices** page of a business workspace (`invoices_ui.py`,
`invoice_detail_ui.py`) lists every document of the inbox that is an invoice,
a credit note, or a payment reminder, with what an invoice has: number,
supplier and customer, invoice, service, and due date, net amount, VAT rate
and amount, total, amount due, currency, payment reference, order, contract,
and buyer references, and, for a credit note or a reminder, the number of the
invoice it is about.

| Module | Does |
|---|---|
| `invoice_reading.py` | Reads the values, from the XML of an e-invoice or from the lines of any other |
| `invoices.py` | The invoice row: values, their sources, payment status, corrections, history |
| `invoice_checks.py` | Findings, e-invoice rules, duplicates, links, totals, due dates, payment evidence |
| `invoice_payments.py` | Payments and credit notes of an invoice, matched to cash-flow transactions; reversal |
| `invoice_payments_ui.py` | The "Payments" part of one invoice's page |
| `invoice_cash_ui.py` | "Cash in and out": what is open by side, with Done or not done per invoice, and the payments found in the cash flow |
| `invoice_matching.py` | Which saved transactions may pay which open invoices: by invoice number, or by party and the exact open amount |
| `einvoice.py` | Now also reads delivery date, VAT breakdown, payment and order references, lines |

**No model reads or checks an invoice.** A value is read only where a line
names it ("Rechnungsnummer: ...", "Umsatzsteuer 19 %: ...", "Zahlbar bis
..."), and keeps its page and line; the detail page shows "Source: page 1"
next to it. One value can be calculated: the due date from "zahlbar innerhalb
von 14 Tagen" and the invoice date, shown as "Calculated from page 1".
Amounts are `Decimal`, never floats, and are stored as text. A label that
ends in a colon takes the value on the line below it ("Rechnungsbetrag
brutto:" / "350,00 EUR"), as invoices laid out as tables write them. Invoices
read by an earlier version without a total are read again from the saved
document once a session; only their empty fields that no person corrected
are filled, each with the history line "Read again from the saved document".

**Cash in and out** (`invoice_cash_ui.py`) counts an invoice as paid only when
a payment for it is recorded, whatever status was set by hand; the page says
so above the tables. Receivables (outgoing
invoices, and credit notes received) are cash to come in; payables are cash
to go out; each side is a table with the open amount per invoice, added up by
currency. Ticking "Done" records a confirmed payment of what is open, dated
today, in the cash flow (`record_payment`, a new transaction); unticking
reverses the payments of the invoice with the reason "Marked not done". A
status set by hand without recorded payments is only changed (to paid or
open), because no money of it was ever entered. Invoices whose direction is
not known are in neither side until a person chooses Outgoing or Incoming in
the table, or Remove for a document that is not an invoice: it is set to
"Other business document" as the person's decision (`remove_from_invoices`),
so the rules do not make it an invoice again, and it stays in the inbox.
Files that look like the same invoice (a PDF and its XRechnung, a copy
uploaded again) are counted once: the file added first is in the table, and
a note names each one left out (`later_copies`), as on the dashboard and
for the assistant.

**The file name opens the document.** The last column of each table is a
`ButtonColumn` (tertiary, so it reads as a file name with an icon). Its
callback (`_request_source`) takes the clicked row, which Streamlit gives
as the row of the data also when the table is sorted, and keeps the
document's ID for the run that follows; the page then opens the document in
a pop-up on the same page (`open_clicked_document`), once. A link
(`LinkColumn`) was not used: Streamlit opens it in a new browser tab, a new
session, which a demo session does not survive. The pop-up highlights the
lines the row's values were read from: the invoice number, the other party
(customer of an outgoing invoice, supplier of an incoming one, both when
the direction is not known), the due date, and the amount due or the total
(`row_marks`). The marks can be on several pages
(`source_preview.render_marked_document`). A value corrected by hand is not
marked, because the line no longer says it.

**Payments found in the cash flow** (`invoice_matching.py`). Bookings that
came in by import (a bank export, a bank statement, a cash report) are
transactions without a link to the invoices they pay. Above the tables, the
section lists the transactions that may pay an open invoice, in code and
without a model: one fits when it goes the right way (money out for a
payable, in for a receivable), is in the invoice's currency, still has an
amount that pays no invoice, and either names the invoice number or payment
reference in its text or counterparty (separators do not matter:
"RT20260900" names RT-2026-0900), or, naming none, has the invoice's party as
counterparty and exactly the open amount, not before the invoice date, with
no other transaction or invoice fitting the same way. A match pays what is
open or what is left of the transaction, whichever is less, so a part
payment leaves the rest open. Nothing is linked by itself: the person
unticks any that is not the payment and clicks "Record the ticked payments";
each is then recorded as a payment by its own transaction
(`record_payment(…, transaction_id=…)`), dated as it was paid and counted
once. After an import, the message says how many of the new transactions
may pay open invoices. With the synthetic documents, the bank statement and
the cash report pay INV-001 (350,00), INV-004 (175,00), REV-001 (650,00), and
100,00 of REV-002, which leaves 180,00 open. An invoice number on the line
below its label ("Rechnungsnummer:" over "MKS-2026-041") is read as well.

**Incoming or outgoing** is the direction of the business document, decided
in the inbox from the business profile. When the profile cannot decide, the
words of the file name do: "Lieferantenrechnung", "Eingangsrechnung", or
"supplier invoice" is incoming; "Ausgangsrechnung", "Kundenrechnung", or
"customer invoice" outgoing. Then the prefix of the number the file name
starts with (`PREFIX_DIRECTIONS`): "INV-" and "ER-" incoming, "REV-" and "AR-"
outgoing; another prefix, or the word "Rechnung" alone, decides nothing. A
reminder or a credit note whose file name names another document
("Gutschrift_zu_INV-002") goes the way of that invoice; only when that
invoice gives no direction does its own prefix decide. A name that says the
document records a payment or lists money ("Zahlungsavis", "Quittung",
"Kassenbericht", "Kontoauszug", "Zahlungsbestätigung", "receipt", "payment
advice") gets no direction from its name at all, so "REV-003_Zahlungsavis_REV-001"
is not counted as a second invoice. Saved invoices whose direction is not
known get one this way too (`directions_from_file_names`), unless a person
decided on them; the reason is noted with the document and in the invoice's
history. The one who writes an invoice, a
credit note, or a reminder is taken as the supplier.

**Findings** say what the app saw, not whether an invoice is valid:

- *Missing:* number, invoice date, supplier, customer, service or delivery
  date, due date, total, the supplier's tax number or VAT ID.
- *Arithmetic:* net plus tax must be the total, to the cent; the tax must be
  the rate times the net amount, within 2 cents.
- *Suspicious:* a due date before the invoice date, an invoice date in the
  future, a negative total, a German VAT ID whose check digit does not fit, an
  outgoing invoice without the tax number or VAT ID of the profile, a reminder
  for an invoice marked paid.

**Small-business rule and VAT are kept apart.** Each invoice gets one VAT
treatment, read from the invoice: VAT is shown, small-business rule (a
reference to § 19 UStG, or tax category E with that reason in an e-invoice),
reverse charge, tax-exempt, or not stated. A small-business invoice is not
asked for a net amount or a tax; it is pointed out if it shows tax all the
same. For outgoing invoices the treatment is compared with the profile's
answer: a profile that says § 19 with an invoice that shows VAT, or without a
reference to § 19, and the reverse, are findings. The app does not decide
which of the two is right.

**Structured invoices** are also checked against a part of the rules of
EN 16931 and XRechnung, named by their numbers: required elements (BR-01 to
BR-16, BR-CO-18), totals (BR-CO-14, BR-CO-15, BR-CO-17), payment terms
(BR-CO-25), and, for XRechnung, BR-DE-1, BR-DE-15, and BR-DE-16. This is not
the official validation (KoSIT): an invoice that passes here can still fail
there.

**Possible duplicates.** The same file uploaded twice is refused by its hash
in the inbox. Two different files are a possible duplicate when they are of
one kind and one supplier and have the same number, or, without a number, the
same date and total. A file whose supplier was not read, such as the PDF view
of an XRechnung, goes with the files of the one supplier that has its number,
if their totals do not differ; if two suppliers have that number, it goes with
neither. Both stay and the page warns about them, but the same invoice is not
counted twice: the counts and open amounts at the top and "Upcoming due dates"
count the file a person gave a payment status (otherwise the first of the
group), and the cash table the file added first.

**The amount still to pay** is one figure on every page
(`invoice_checks.amount_to_pay`): what is open after the payments recorded, or,
while nothing is paid, what a payment reminder of the invoice asks for if that
is more (its fees). "Upcoming due dates" on the Invoices page and the invoice
events of the Action center and the dashboard show it, and an event's amount
follows a payment or a reminder that arrives.

**Reminders and credit notes** are linked to the invoice whose number they
name, if it is in the workspace. A reminder adds nothing to the totals; a
credit note counts against the open amounts of its direction.

**Payment status** is one of not known, open, paid, partially paid, disputed,
and starts as not known. Once a payment is recorded (see "Payments" below),
the status follows the payments and cannot be set by hand until they are
reversed. Before that, only a person sets it. `set_payment_status` refuses
"paid" and "partially paid" without the person's confirmation (a ticked box on
the page), and nothing else in the app writes the status. Lines of bank
records in the workspace that name the invoice number, or the other party and
the exact amount, are shown as possible evidence with a link to the line; they
can be noted with the status, and change nothing by themselves.

**Corrections.** Every value, the kind, the direction, and the VAT treatment
can be corrected. An entry is checked for its form (date, amount, rate,
currency code); a corrected value replaces the value read and is marked
"Corrected by you". Every correction and every change of the payment status is
a row of `invoice_changes` with the value before and after, the time, and a
note: that is the history shown on the page. The uploaded file is never
changed.

Two people may have the same invoice open. The form remembers the version it
showed (`invoice_version`) and sends only what was changed in it; the save
runs in one transaction that first locks the database (`BEGIN IMMEDIATE`) and
checks that version. If the invoice was changed elsewhere in the meantime,
nothing is saved, the page says so and shows the latest values, and the
corrections are entered again. Corrections of different fields never undo
each other. A change of the payment status is saved the same way.

Every other change that reads before it writes does so in one such locked
transaction too (`document_store.write_transaction`): a payment or a split
payment (what is still open), a setting off, a reversal, an edit or delete of
a cash flow transaction, the categories, a recurring rule, rolling back an
import, and the category or direction the rules find for a document. Two tabs
paying the same invoice at the same moment pay it once; the second is told
that nothing is open any more.

**The dashboard part** of the page, also shown on the workspace's dashboard:
the number of incoming and outgoing invoices, the open amount of each
(open, partially paid, disputed), what has no status yet, the next due dates
with days overdue, and the possible duplicates.

**Payments: invoices and the cash flow.** `invoice_payments.py` and
`invoice_payments_ui.py` connect an invoice to the transactions of the cash
flow.

- An incoming invoice is a **payable** (money the business owes), an outgoing
  one a **receivable** (money owed to the business). A credit note is the
  other way round: an incoming credit note is a refund the business receives.
- **Reading an invoice changes nothing in the cash flow.** A payment is
  entered only when the person states the amount and the day, ticks "I
  confirm that this was paid as I state here", and clicks "Record payment".
- The payment is one row of `invoice_settlements` and one transaction:
  either one the person entered before and now links, or one entered for it
  (source "From an invoice payment", operating expense for a payable,
  operating income for a receivable). A transaction that may already be this
  payment (it names the invoice, or has the same amount within 7 days) is
  offered first; entering a new one anyway is refused unless the person
  chooses "Enter a new transaction for this payment". So the same money is
  never counted twice.
- **Partial payments** leave the rest open; the invoice is "partially paid"
  with the amount paid, and "paid" when nothing is open. More than is open is
  refused. **One transaction can pay several invoices**
  (`record_split_payment`), when they go the same way and are in the same
  currency, and only up to the transaction's amount.
- **Duplicates are refused**: the same transaction twice for one invoice
  (also by a unique index), the same credit note twice for one invoice.
- **Credit notes** can be set off against an invoice of the same direction
  and currency: both are settled by the amount and no money moves, so the
  cash flow does not change. A refund actually paid or received is recorded
  as a payment of the credit note.
- **Reversal** needs a reason. The row stays, marked reversed; a transaction
  entered for the payment is deleted (soft) unless it still pays another
  invoice, a linked transaction the person entered stays. The invoice is open
  again by the amount, and both histories say what happened. A transaction
  that pays an invoice cannot be deleted, change its type or currency, or go
  below what it pays, until the payment is reversed.
- The invoice page shows total, paid or received, and outstanding; the list
  shows "settled …, outstanding …" for each invoice, and the open amounts of
  the dashboard follow the payments.

Example: an incoming invoice of 500,00 EUR with a confirmed payment of 200,00
EUR is partially paid, 300,00 EUR is outstanding, and the cash flow has
200,00 EUR of operating expenses.

**Limits.** The lines of an invoice (items, quantities) are not read, only
its totals. Several VAT rates are shown as a list and their taxes added; the
rate check then does not run. Amounts in other currencies are totalled
separately and not converted, and a payment must be in the invoice's
currency. Nothing is set off or matched without the person: a credit note is
set off and a transaction linked only when the person chooses it. Reversing
one invoice of a payment that paid several keeps the transaction at its full
amount (change it in the cash flow if needed). Only German wording is known.
The assistant does not answer questions about invoices yet.

## Action center: business deadlines

The **Action center** of a business workspace (`business_actions_ui.py`) lists
what the workspace's documents ask to be done, and by when. It extends the
deadline calendar the app already had: an event is shown from its first
reminder day on, appears in the month view of the Calendar page, and can be
downloaded as a calendar file, all with the calendar's own code
(`calendar_store.py`). The dashboard shows the same summary. A "Show" control
above the list narrows it to the overdue events, those due within 7 days, or
those to check, the same groups the counts at the top use.

**Done, and when.** Every invoice and deadline that is listed has a Done
button: in the Action center, under "Upcoming deadlines" and "Next deadlines"
on the dashboard, and under "Upcoming due dates" on the Invoices page. Done
on an invoice to pay or to be paid records the payment of what is still
open, dated today, as ticking "Done" in the cash table does
(`invoice_cash_ui.mark_invoice_done`), and completes the invoice's events at
once (`complete_payment_events`). So the time it was completed is the time it
was paid, not the time a page next synced the events; unticking "Done"
opens them again. Completed events are listed under "Completed", the latest
first, each with "Completed on 08.12.2026 at 22:15." (`completions`, from
the event's history); the dashboard lists the latest 20, the Invoices page
its paid invoices under "Paid" with the day paid and when it was marked
paid. Calendar deadlines keep when they were marked done (`done_at`). Times
are saved in UTC and shown in the time zone of the user's browser
(`shown_time.py`, `st.context.timezone`).

| Module | Does |
|---|---|
| `business_event_detection.py` | Finds events in documents and invoices, by rules in code |
| `business_events.py` | The event: its date and how it came about, status, reminders, history |
| `business_rules.py` | The legal deadlines the app may calculate: versioned, with sources |

**What is found**

| Event | From | Date |
|---|---|---|
| Supplier invoice to pay | incoming invoice not marked paid | its due date, or the later day a reminder sets (the event moves to the reminder) |
| Customer invoice awaiting payment | outgoing invoice not marked paid | its due date; overdue after it |
| Insurance renews | "Vertragsablauf", "Hauptfälligkeit" of a liability policy | stated, or the next yearly date |
| Last day to cancel | "Die Kündigung muss spätestens am ... zugehen", or the end of a contract and its period of notice | stated, or calculated |
| Minimum term ends | start and length of a subscription's term | calculated |
| Commercial lease date | end or option date of a lease (the date after the words, not the first on the line) | stated |
| Payment under a contract | "zahlbar bis", "fällig" in a contract, such as a deposit | stated |
| Request in a document | "bis zum ..." with a request in any other document, such as a form to return | stated |
| Payment to the tax office | "Fällig am ..." in a letter of the tax office | stated |
| Reply to the tax office | "bis zum ..." with a request | stated |
| Objection period (Einspruch) | a notice that names the objection, and its date | legal rule |
| Request of an authority | chamber, authority, or registration letter with a date | stated |
| Price changes | "Preisanpassung", "Beitragsanpassung", "Staffelmiete" with a date | stated |

**What an event keeps:** its type, the workspace, the source document, page,
and line, the day its period starts from, the due date, whether the action is
required by the document or suggested by the app, priority, confidence,
status, reminder days, the responsible person (the owner of the business
profile, changeable), and the legal rule with its version where one was used.

**Stated and calculated dates are kept apart.** Each event has one of four
bases, shown with it: stated in the document, calculated from terms in the
document, calculated by a legal rule, or set by you. A calculated date carries
a flag that says what it was calculated from.

**Legal rules are few, versioned, and checked.** `business_rules.py` holds one:
the objection period of a tax notice (§ 355 Abs. 1 AO: one month; § 122 Abs. 2
Nr. 1 AO: a posted notice counts as received on the fourth day; § 108 Abs. 3
AO: an end on a Saturday, Sunday, or holiday moves to the next working day).
The version `2025-01` applies to notices posted from 1 January 2025
(Art. 97 § 1 Abs. 15 EGAO) and names its four sources at
gesetze-im-internet.de and the day they were compared (1 December 2026). A
notice dated earlier gets no calculated deadline, because no rule for that time
was checked. To change a rule, add a version; an event names the version it
was calculated with.

**Uncertainty is said, not hidden.** The day a notice was received is never
known to the app, so the objection period is counted from the date of the
notice and flagged; holidays of single states are not considered (which can
only make the date earlier); a notice without a date, a contract without a
period of notice, or a document marked "Needs review" each get a flag, and
where a date cannot be calculated the event has none until a person sets it.

**No deadline from the kind of business.** Every event has a document and a
line. A business profile alone creates nothing: no VAT return dates, no
advance payments, nothing the app would have to assume.

**One event, one set of reminders.** An event has a key that names the thing
itself (for an invoice: supplier and number), so a second file of an invoice,
or looking through the documents again, adds nothing. Each event is shown once
in the reminders, however many reminder days it has.

**What a person can do:** complete, dismiss (it stays stored, so it is not
found again), snooze for some days (the due date stays; the event returns by
itself), reschedule (the date before is kept in the history), reopen, and set
reminder days and the responsible person. An invoice event follows its
invoice: a corrected due date, a reminder that arrives (priority rises), a
payment the person confirms (the event completes itself).

**Nothing is sent.** The app has no e-mail or push notifications. The one way
out is the calendar file, which the person downloads after ticking a
confirmation that says what the file contains.

**Limits.** Dates are found by German keywords in typical wording; a deadline
worded differently is missed, and the page says to check the document.
Documents are looked through once, when added: changing a document's category
later does not look again. The objection period assumes the notice was posted
on its date. Only nationwide holidays are known. Leases, subscriptions, and
contracts give events only where they state an end or a start with a term.
There is one user per account, so "responsible" is a name, not an account.

## Contracts and insurance

The **Contracts & insurance** page of a business workspace (`contracts_ui.py`)
shows what the workspace's policies, leases, and other contracts state, what
changed between the versions of a contract, and what a comparison of insurance
clauses with the policies found. It extends two things the app already had:
the insurance review of the Personal workspace (`insurance_review.py`), whose
way of telling policies apart by their number it reuses, and the rule that the
app never recommends insurers or gives insurance advice. Nothing on the page
asks a model.

The policies and the other contracts are each listed in a table
(`contract_row`), one row per contract with what stands as of its last
document: for a policy the kind of insurance, insurer, policy number,
start, end, period of notice, and premium; for another contract its type,
contract partner, contract number, start, end, period of notice, and costs.
Both show the documents and whether one of them is marked "Needs review".
Below each table, every contract opens with each value, its source, and
the changes between versions.

| Module | Does |
|---|---|
| `contract_reading.py` | Reads the facts of a document, by rules in code |
| `contracts.py` | The facts, their storage, contracts with their versions and changes |
| `coverage_checks.py` | Compares insurance clauses with policies; the five results |
| `overlap_reviews.py` | Possible overlaps a person marked as verified, kept in the workspace |

**Documents:** business and professional liability insurance, commercial
property insurance (a category of its own since this version), commercial
rental agreements, supplier and service contracts, and subscriptions.

**What is read**, each value with its page and line:

| | From | Example line |
|---|---|---|
| Parties | every contract | "Versicherungsnehmer: ...", "zwischen ... (Vermieter)" |
| References | every contract | "Versicherungsschein-Nr.: ...", "Vertragsnummer: ..." |
| Start, end, renewal, notice, minimum term | every contract | "Vertragsablauf: ...", "verlängert sich um ein Jahr" |
| Recurring costs | by kind: premium, rent and service charges, fee | "Jahresbeitrag: 480,00 EUR" |
| Coverage limits | policies | "Personen- und Sachschäden: 3.000.000,00 EUR" |
| Deductibles | policies | "Selbstbeteiligung je Schadenfall: 250,00 EUR" |
| Exclusions | policies | "Nicht versichert sind: ...", "... nicht mehr versichert" |
| Insurance requirements | leases and other contracts | "Der Mieter ist verpflichtet, eine Betriebshaftpflichtversicherung ... abzuschließen" |

Limits, deductibles, and exclusions are read only from policies, and
requirements only from the other contracts, so that "Die Haftung ist
ausgeschlossen" in a service contract is not taken for an exclusion of an
insurance. What no line states is left out.

**Versions.** Documents with the same policy or contract number are one
contract. A change notice ("Nachtrag") is a later version that replaces only
what it states; a new policy replaces the one before it, and what it no longer
states is listed as "No longer stated", not as removed. The page lists each
change with the old value, the new one, and both lines.

**Findings.** Each insurance clause of a lease or contract is compared with the
policies of the workspace and gets one result:

| Result | When |
|---|---|
| Confirmed exclusion | a policy document states an exclusion that names the required risk |
| Potential gap | the policy states an amount below the required one |
| Possible overlap | two policies with different numbers are the same kind of insurance |
| Insufficient information | no policy of the kind is among the documents, the policy says nothing about the risk or its amount, or a change notice is here without its policy |
| No identified gap | the policy states what the clause asks for |

Every finding cites the lines it rests on, in the contract and in the policy.

**A verified overlap is no longer shown** (`overlap_reviews.py`). A possible
overlap has a "Mark as verified" button: the person has compared the two
policies. The overlap is then left out of the findings, of "Findings to
check" on the page and the dashboard, and of the findings the assistant
reads (which lists it under `overlaps_verified_by_the_user`). It is kept in
the workspace's `workspace_settings`, as the kind of insurance and the keys
of the two policies (`Finding.contracts`), so a third policy of the kind is a
new pair and is shown. "Verified overlaps" lists the verified ones, each
with "Show again".

**Nothing uncertain is shown as a fact.** A finding says what documents state
("The policy states 3.000.000,00 EUR, which is less than the contract
requires"), never that someone is or is not insured. Each result carries a
note on what it does not mean: a confirmed exclusion is the wording of a
document, not a judgement on a claim; a potential gap is a comparison of two
numbers; missing documents are not missing policies; "No identified gap" does
not confirm cover. A clause that obliges the other party is not compared, and
where the app cannot tell which party is the business, it says so.

**Limits.** Facts are found by German keywords in typical wording; a clause
worded differently is missed. The general terms of a policy (AVB) are known
only if they were added as a document of the same policy number. A document
without a policy or contract number is a contract of its own. Values cannot
yet be corrected by hand on this page. A policy for the wrong kind of risk in
the right kind of insurance is not detected. The assistant's answers do not
use these findings yet.

## Business forms

The **Business forms** page of a business workspace (`business_forms_ui.py`)
prefills five forms of a German Einzelunternehmen from the workspace's own
data. It reuses the Form assistant's engine (`form_filling.py`): reading the
fields of a fillable PDF, writing values into a copy of it, the text sheet of
values, and the splitting of names and addresses. What differs is where the
fields come from: the Form assistant asks the model which fields an unknown
form has; here the forms are known, so their fields are fixed in code and no
model is asked.

| Module | Does |
|---|---|
| `business_form_specs.py` | The five forms: fields, conditions, checks |
| `business_form_facts.py` | What is known about the business, each value with its source |
| `business_forms.py` | The state of every field, the checks, and the worksheet |
| `business_form_pdf.py` | The uploaded blank form filled in, fillable or flat; the PDF the app makes |

| Form | Output |
|---|---|
| Gewerbe-Anmeldung (GewA 1) | worksheet; PDF made by the app; filled-in copy of an uploaded blank form |
| Gewerbe-Ummeldung (GewA 2) | worksheet; PDF made by the app; filled-in copy of an uploaded blank form |
| Supplier onboarding form | worksheet; PDF made by the app; filled-in copy of the customer's form |
| Insurance claim notification | worksheet; PDF made by the app; filled-in copy of the insurer's form |
| Fragebogen zur steuerlichen Erfassung | preparation worksheet only |

**Where values come from.** The business profile; the Gewerbeanmeldung among
the business documents (premises, registered activity, start); the IBAN of a
bank record; the tax number of a letter of the tax office; insurer and policy
number of the policies. Every field shows its sources, a document's with page
and line.

**The state of a field:**

| State | Means |
|---|---|
| Prefilled | the sources agree, and one is the profile or a document a person confirmed |
| Awaiting confirmation | the only source is a document nobody confirmed, or the field is one a person must confirm (a new address) |
| Conflicting | the sources give different values; the person chooses and confirms |
| Missing | no source has a value |
| Entered by you, Confirmed by you | what the person typed or confirmed |

**Newer registrations replace older ones.** When two or more registration
documents (a Gewerbeanmeldung and a later Gewerbeummeldung) state a fact, only
the value of the newest one counts (`newest_registration`, by the latest date
each document states), so a move is not shown as a conflict; a value of a
document a person confirmed is always kept. A profile that answers "I don't
know" for the commercial register gives that field no value.

**Nothing is made up.** A tax number, an IBAN, or an ID that no source states
stays empty. The app has no home address, date of birth, or tax identification
number, and does not take them from anything else: the business address is not
offered as the home address. The name entered in the commercial register is
asked for, not built from the names the app has.

**Legal name and trading name** are separate facts and separate fields: the
owner's name (GewA field 4 and 5) and the name of the business (field 3),
which is empty when the owner works under their own name.

**Conditional fields.** Fields 1 and 2 only for a business in the commercial
register; the previous and the new premises only for a move; the VAT ID unless
the small-business rule applies; the police reference only when the police was
informed.

**Checks, in code:** postal code, date, address, tax number, tax
identification number (11 digits), VAT ID with its check digit, IBAN with its
check digits (ISO 13616), e-mail, phone.

**Review before export.** `export_blockers()` names what is in the way:
conflicts, values awaiting confirmation, needed fields, values that are not
well-formed, and the review the person has to state. The worksheet and both
PDFs refuse while anything is. The app submits nothing: the person signs and
hands in the form.

**Uploading the blank form.** Every form but the ELSTER worksheet takes the
blank form the person was given: the Gewerbeamt's print, a customer's
supplier form, an insurer's claim form. Right after the upload the page says
how many fields of the form have a place in it, or that none has. The values
are written into a copy once the form is reviewed (`fill_blank_form`):

- *Fillable PDF:* into its text fields, matched by their labels (the `pdf`
  pattern of each `FormFieldSpec`).
- *Flat PDF*, printed with lines such as "Steuernummer: ________": on the
  line after each label. The same patterns find the label; the number a form
  prints before it is left out, and a label printed on two lines is read
  whole. Each field goes on the first line whose label fits. A line whose
  label names several fields gets all their values ("PLZ und Ort" → "00761
  Musterbach", "Telefon / E-Mail"), and one asking for an address as a whole
  ("Anschrift") gets street, postal code, and town. A long value is shrunk
  until it fits its line.

The caption under the download says how many values were written and how
many have no place in the PDF; those are on the worksheet. Without an upload,
**Download the filled-in form (PDF)** gives a PDF the app makes: every field
with its value, a line for each empty one, the place to sign, and the source
of each value.

**Official PDFs.** The layout of GewA 1 and GewA 2 (field numbers and labels)
was read on 2 December 2026 from Anlage 1 and 2 of the
Gewerbeanzeigeverordnung at gesetze-im-internet.de, which publishes them as
scans; the app's own text recognition read them. The forms themselves are not
shipped with the app, because each Gewerbeamt hands out its own print: the
person uploads it as above. The uploaded file is not changed and not saved.
The Fragebogen zur steuerlichen Erfassung is filed
in ELSTER only, so for it there is a worksheet to prepare the entries, and no
PDF.

**Limits.** Boxes of a PDF are not ticked; the worksheet lists what was
chosen. Fields of a PDF are found by their labels, so a PDF with unlabelled
fields gets few or no values. A flat form needs its text and lines as text: a
scanned form, an image without text, has nothing to match. German labels are
known, the patterns of the fields; a form in another wording leaves those
values to the worksheet. Only the fields a sole proprietor usually fills
in are prepared; the page names the rest by number. The labels of the ELSTER
worksheet are the app's own, not ELSTER's. A draft lives in the browser
session and is not saved. Whether a form applies (a move to another
municipality is a new registration, not an Ummeldung) is for the person and
the Gewerbeamt to decide.

## The assistant in a business workspace

In a business workspace the chat on the Documents page is the same graph as in
Personal (`chat_graph.py`): it searches the saved documents by meaning (and numbers exactly), may
call tools, and checks its answer. Two things are added when the open
workspace is a business one (`tool_registry.py`): five tools that give the
structured data of the business modules, six cash flow tools (below), and
instructions for them (`business_chat_tools.py`,
`cash_flow_assistant_tools.py`). The Personal insurance review tool is left
out there; the contracts tool takes its place.

| Tool | Gives | For |
|---|---|---|
| `list_business_invoices` | invoices by direction, due date, and payment, with totals | "Which supplier invoices are due this month?", "Which customer invoices have no confirmed payment?" |
| `sum_business_spending` | what suppliers invoiced in a period, by supplier (invoiced, not paid) | "What did my suppliers invoice in November?" |
| `list_business_deadlines` | the events of the Action center | "Which contracts renew soon?", what a letter asks for by when |
| `review_business_contracts` | contracts, changes between versions, coverage findings | "What changed in my insurance premium?" |
| `business_form_data` | reusable facts with sources; the state of a form's fields | "What can be reused in forms?", "Which documents are missing for ...?" |

What a letter of the tax office asks for comes from the search of the
documents, as before; its dates from `list_business_deadlines`.

### Cash flow analysis in the assistant

Six approved tools answer questions about the money that actually came in and
went out, as entered on the Cash flow page, in German and English:

| Tool | Gives | For |
|---|---|---|
| `get_cash_flow_summary` | cash received, cash paid, net; operating figures; every month with its status; averages over whole months; negative months; closing balance | "What was my cash income in November?", "What is my average monthly cash outflow?", "Which months had negative net cash flow?" |
| `get_income_by_category` | operating income by category, with the transactions behind each total | "What was my income by category in 2025?" |
| `get_expenses_by_category` | operating expenses by category, with the transactions behind each total | "How much did I spend on materials in 2026?", "Wie viel habe ich für Material ausgegeben?" |
| `compare_financial_periods` | two periods: totals, months, categories, differences and percentages, the categories that grew most with their transactions, warnings | "Compare January-November 2025 against 2026", "Which expense category increased most?", "Why were my expenses higher in October?" |
| `get_open_invoices` | invoices still open, with recorded payments and the transactions that paid them | "Which supplier invoices are still open?" |
| `get_transaction_history` | the transactions that fit a period, type, category, or text, with their sums | "Welche Zahlungen an Werbung Muster gab es 2026?" |

How a question is answered:

1. **Routing.** `route_question` reads the wording (English and German) and
   decides whether the question needs figures of the cash flow, evidence of
   documents, or both. The model is told which tools to call, and, for a
   "why" question, to back the transactions with the excerpts or
   `search_saved_documents`. A tool switched off on the Tools page is not
   pointed to. The routing is a hint; the model still decides.
2. **Authorized, read-only queries.** Each tool is a thin wrapper of one
   function in `cash_flow_assistant.py` or `cash_flow_period_comparison.py`.
   Every call checks the open workspace again: another account's workspace is
   refused (`WorkspaceAccessError`), so is Personal, and so is a business
   workspace other than the one the tools were built for, if the workspace
   was switched during the answer. The functions only read, through the
   existing services of the cash flow; a test compares every table before and
   after all six tools ran.
3. **No SQL from the model.** The model passes typed values only: a period
   (`2026`, `2026-11`, `2026-01..2026-11`), a category name (English or
   German: "Material", "Miete"), a direction, a type from a fixed list. They
   are checked and bound as parameters; text that looks like SQL is searched
   for as text.
4. **Deterministic calculations.** Every total, average, difference, and
   percentage is a `Decimal` computed in code, with the rules of the
   dashboard and the Year over year tab (operating figures without owner
   money, loans, or transfers; N/A for a prior amount of 0; averages over
   whole months only). The same data gives the same result and the same
   fingerprint.
5. **Verified results to the model.** The results are masked like all tool
   results. The instructions tell the model to repeat figures as the tools
   return them, never to work one out, and to explain a change only with the
   categories and transactions a tool returned and what documents state about
   them. The answer check flags any amount that is in no tool result and no
   excerpt.
6. **Period and source.** Every result names its period (and the day it is
   counted up to), its currency, and its source (the cash flow of this
   workspace, the number of transactions, a fingerprint); each transaction
   names its counterparty, description, and linked document or invoice.
7. **Missing or incomplete information.** `incomplete_or_missing` and
   `warnings` list months before the records (no figure, not 0), a month in
   progress, months with nothing entered, transactions not reconciled, other
   currencies, entries changed after they were entered, and periods of
   different length; the answer must repeat what bears on it.

**Evaluation.** `evaluation/cash_flow_questions.json` holds 18 questions (9
English, 9 German) with the tool call each needs and the figures it must
return, worked out from the rules of the synthetic history
(`tests/cash_flow_history.py`), not from the code.
`tests/test_cash_flow_assistant.py` runs every one against the real tools and
checks the routing; `tests/test_cash_flow_assistant_chat.py` covers the
integration, authorization, isolation, read-only access, and answers in both
languages through the answer graph.

**Sums and dates are computed in code.** Totals are decimal sums made by the
tools: a credit note is subtracted, a second file of the same invoice is
listed and counted once, an invoice without a date or an amount is named as
left out. The instructions forbid the model to add or compare itself, and the
existing check flags a date that no document or tool result states.

**Sources.** Every entry of a tool result names its document, page, and
passage, in the form the answer check already knows, so an answer can cite it
like an excerpt.

**Status is not payment.** An invoice's payment status is what the person set
in the app. The tool returns it apart from lines of bank records that name the
invoice or its party and amount, and says so; the instructions tell the model
to write "marked as paid" or "no payment confirmed". No tool changes a status.

**No tax or legal conclusions.** The instructions rule out saying what tax is
owed, whether a rule applies, whether a clause is valid, or whether an
insurance covers a damage; coverage findings are repeated with the note that
says what they do not mean. Where nothing is stated, the tools return empty
values and the document that would state them (for a form: "a business bank
record" for a missing IBAN), so the answer can ask for it.

**Authorization and isolation.** The tools, the search, and the saved
conversations all use the database of the open workspace, which is resolved
for the signed-in account before anything is read
(`document_store.resolve_database_path`); another account is refused before a
single text is embedded. A Personal document is in another database and cannot
be found from a business workspace, nor the other way round. A conversation is
saved in the workspace it was held in. Tool results are masked like all other
tool results before the model sees them.

**Languages.** Questions in English and German (and the app's other
languages) work as in Personal: the tools return data in English with the
German passages of the documents, and the answer is written in the user's
language.

**Limits.** Whether the model calls the right tool and words its answer as
told is a matter of the model: the tests script the model, so they verify the
tools' figures, sources, the checks, and the isolation, not a real model's
wording. Invoices have no spending category, so "supplies" is answered by
supplier. The tools are not listed on the Tools page and cannot be switched
off there.

## Business dashboard and export

The **Dashboard** is the first page of a business workspace
(`business_dashboard_ui.py`). Its figures are computed in code from the
workspace's own database (`business_insights.py`); no model is asked.

| Component | Shows |
|---|---|
| Documents | saved documents, open deadlines, conversations; how many documents match the filter |
| Invoices | incoming and outgoing invoices, open amounts |
| Invoiced and paid | revenue and costs invoiced, next to what the person marked as paid or open, and what has no status |
| Costs by VAT treatment | net, VAT, and gross of supplier invoices, by the treatment each states |
| Compared with before | this month against last month, this year to date against the same days of last year, and twelve months as bars |
| Invoice status | every invoice of the period with dates, amounts, VAT treatment, and payment status |
| Upcoming deadlines, contract renewals | events of the Action center in the next 30 days; ends, renewals, last days to cancel |
| Recurring business expenses | costs contracts state, with a year's amount as an estimate |
| Documents requiring review, recent activity | documents waiting for a person; the last eight added |
| Question box | hands a question to the chat of the Documents page, in this workspace |

**Filters.** A period (this or last month, this or last year, all time, or a
custom range) and categories. The period selects invoices by their invoice
date and other documents by the day they were added. Deadlines, renewals,
recurring costs, and the comparisons are about now and do not follow it.

**What the figures are, and are not.** The page says under its filters that it
is an overview of uploaded documents and of what the person marked as paid:
not bookkeeping, not a tax return, and not a cash-flow statement.

- *Revenue invoiced is not money received.* "Customer invoices (revenue
  invoiced)" is the sum of outgoing invoices; "Marked as received by you" is
  what the person set to paid on the Invoices page. No bank account is read.
- *Confirmed and estimated are apart.* Confirmed: a status the person set, a
  cost a contract states. Estimated, and labelled so: totals of invoices
  without a status, and a year's cost projected from a monthly one.
- *VAT is explicit.* Costs are given net, VAT, and gross by the VAT treatment
  each invoice states (VAT shown, small business, reverse charge, exempt, not
  stated). Nothing is converted, and whether VAT can be deducted is not
  decided.
- *Each invoice once.* A second file of an invoice is listed and counted once,
  a credit note is subtracted, a reminder is not counted, and an invoice
  without a date is named and left out of every dated figure.
- A contract in which the business is the one who is paid is not listed as an
  expense.

**Original documents.** Every listed document, deadline, cost, and invoice has
a link that opens the saved document.

**Export for the tax adviser** (`business_export.py`), for the period of the
dashboard and the categories chosen (by default invoices, e-invoices,
reminders and credit notes, bank records, payment advices, receipts and
cash reports, letters of the tax office):

| File | Holds |
|---|---|
| `invoices.csv` | one row for each invoice, credit note, and reminder: the values read, VAT treatment, payment status and whether the person set it, corrected fields, possible duplicates |
| `documents/`, `originals/`, `invoice-xml/` | the saved PDFs, the files as uploaded where they differ, and the XML of structured invoices, unchanged |
| `manifest.json` | every file with its SHA-256 and size, and for each value the page and line it was read from |
| `README.txt` | in German and English, what the export is and is not |

The CSV can also be downloaded alone. The ZIP needs a tick that the person
wants the documents outside the app; nothing is sent by the app. Text cells
that a spreadsheet would run as a formula are made harmless.

**Layout.** The page uses the app's own components (Streamlit columns,
metrics, tables), which stand side by side on a wide screen and stack on a
narrow one. It is a wide page, as are Invoices, Cash flow, and Contracts &
insurance, so the amounts of side-by-side metrics are not cut off. Below the
filters the figures are on four tabs: "What is due" (the Action center's
counts, upcoming and next deadlines), "Invoices", "Contracts & costs"
(renewals, recurring costs, contracts), and "Documents" (review and recent
activity); the export is below the tabs.

**Limits.** Figures are by invoice date, not by payment or service date. There
are no spending categories. The yearly comparison compares invoice totals, not
profit. Bank records are not read for the figures. The layout was checked by
the page tests, not on a phone.

## Cash flow

The **Cash flow** page of a business workspace (`cash_flow_ui.py`) is where
the person enters what the business took in and paid out: one transaction at
a time, by hand. It is a record of what was entered. It is not bookkeeping,
not an Einnahmenüberschussrechnung, and not tax advice, and the page says so.

| Module | Does |
|---|---|
| `cash_flow.py` | The transaction: checking an entry, adding, changing, deleting, restoring, history |
| `cash_flow_opening.py` | The opening balance, of all accounts or of one, and its history |
| `cash_flow_queries.py` | Filter, sort, pages; the sums by currency; the balance on a day |
| `cash_flow_categories.py` | The categories of a workspace: adding, renaming, archiving, deleting; sums by category |
| `cash_flow_recurring.py` | Recurring entries, the days they fall on, planned entries, marking one as completed |
| `cash_flow_ui.py` | The page: summary, opening balance, entry form, list |
| `cash_flow_plan_ui.py` | The tabs "Planned and recurring" and "Categories" of the page |
| `cash_flow_dashboard.py` | The dashboard figures: periods, money in and out, months, averages, categories, drill-down, what is incomplete |
| `cash_flow_charts.py` | The Altair charts of the dashboard; they draw what the dashboard counted |
| `cash_flow_dashboard_ui.py` | The tab "Overview" of the page: filters, figures, charts, drill-down, planned entries |
| `cash_flow_comparison.py` | Two years compared: same period or complete years, months, categories, missing periods, warnings |
| `cash_flow_comparison_charts.py` | The Altair charts of the comparison |
| `cash_flow_comparison_report.py` | The comparison as a CSV file and a PDF report |
| `cash_flow_comparison_ui.py` | The tab "Year over year" of the page |
| `cash_flow_assistant.py` | The read-only figures of the assistant's cash flow tools: summary, categories, open invoices, transactions |
| `cash_flow_period_comparison.py` | Any two periods compared for the assistant, with the transactions behind the changes |
| `cash_flow_assistant_tools.py` | The six cash flow tools, their instructions, and the routing of a question |
| `cash_flow_csv.py` | Reading a CSV file: refused files, separator, encoding, column mapping, German dates and amounts |
| `cash_flow_import.py` | The import: preview, corrections, duplicates, confirmation, batches, provenance, rollback |
| `cash_flow_import_ui.py` | The tab "Import" of the page |
| `cash_flow_reports.py` | The management reports: monthly, annual, categories, manifest, PDF with charts, ZIP |
| `cash_flow_reports_ui.py` | The tab "Reports" of the page |

**No model is asked anything.** Every sum is counted in code. Amounts are
`Decimal`, never floats, and are stored as text with two decimal places; an
amount is always above 0 and at most 999.999.999,99, and the type says
whether the money came in or went out.

**Nine types, and what each does:**

| Type | Operating result | Balance |
|---|---|---|
| Operating income | + | + |
| Operating expense | − | − |
| Owner contribution | – | + |
| Private withdrawal | – | − |
| Loan receipt | – | + |
| Loan repayment | – | − |
| Deposit paid (Kaution) | – | − |
| Deposit returned | – | + |
| Internal transfer | – | – |

A deposit, such as the Mietkaution of a lease, is money the business still
owns: paying it lowers the balance but is no expense, and getting it back is
no income. The Cash flow page lists deposits under the totals when there
are any, and the annual report has a row for each.

A transfer between the business's own accounts (bank to cash box) is shown in
the list and counted as a transfer only: it is in no sum of income or
expenses and does not change the balance of all accounts together.

**Accounts.** Each transaction is on the bank account or the cash box
(`account`; empty means: the cash box when it was paid in cash, else the
bank account). The balance of each account is counted on its own, from an
opening balance of its own (`balance_on(…, account=…)`, `account_balances`).
A transfer is saved on each account it touches, with its direction
(`transfer_direction`: into or out of that account), so it raises one
balance and lowers the other; a transfer without a direction changes no
account balance, and the page says how many there are. The summary shows
the balance of each account that has an opening balance, next to the
balance of all accounts together. With the synthetic data, the bank account
goes from 1.487,01 to 1.299,01 in November 2026 and the October statement
ends at 1.487,01. Only operating income and operating
expenses have a category, and only one of their own kind. Amounts in different currencies are never added to each
other.

**A transaction** has an ID, the workspace it is in, date, type, amount,
currency, category, description, payment method, counterparty, source
("entered by hand", "from a planned entry", "from an invoice payment", or
"imported from a CSV file"), an
optional document and an optional invoice of the same workspace, a
reconciliation status the person sets, and the times it was entered and last
changed. Naming an invoice does not mark the invoice as paid; only a payment
recorded on the Invoices page does (see "Payments" under Invoices).

**Changing and deleting.** Every change is written to `cash_flow_changes`
with the value before and after and an optional note. Deleting is a soft
delete: the row stays, leaves every list and sum, and can be restored with
"Show deleted transactions". A deleted transaction cannot be changed.

**The opening balance** is what the business had at the start of a day.
Transactions from that day on are added to it; earlier ones are taken to be
in it already. Each time it is set, a new version is kept. It is set for all
accounts together, for the bank account, or for the cash box.

**The functions** follow the convention of the other modules: the app has no
HTTP server, so the "API" is the functions of `cash_flow.py` and
`cash_flow_queries.py` (`add_transaction`, `update_transaction`,
`delete_transaction`, `restore_transaction`, `get_transaction`,
`transaction_history`, `set_opening_balance`, `list_transactions`,
`find_transactions`, `totals`, `balance_on`; for categories `add_category`,
`rename_category`, `archive_category`, `restore_category`, `delete_category`,
`category_summary`; for recurring entries `add_recurrence`, `end_recurrence`,
`delete_recurrence`, `generate_planned`, `list_planned`, `complete_planned`,
`skip_planned`). Each works on the database of
the open workspace of the signed-in account and takes no workspace ID from
the caller; another account's workspace, or an ID that is not one, is
refused with `WorkspaceAccessError`. Writing is refused in the Personal
workspace.

**Categories.** Every business workspace starts with three categories for
income (Service revenue, Product sales, Other operating receipts) and ten
for expenses (Materials, Business rent, Utilities, Marketing, Software
subscriptions, Insurance, Travel and transport, Professional services,
Office supplies, Other operating expenses). On the "Categories" tab a
workspace can add its own, rename any, and archive what it no longer uses.
An archived category is no longer offered for a new entry; the transactions
that have it keep it, and it can be restored. A category can be deleted only
while no transaction (a deleted one counts, because it can be restored) and
no recurring entry uses it; a default category can only be archived. Within
income, and within expenses, a name is used once. The default categories are
in code; the table of a workspace holds only what it added or changed. The
tab also shows the sums by category for a time: number of transactions,
total, and share of all income or of all expenses, by currency.

**Recurring and planned entries.** A recurring entry is a rule ("850 EUR
business rent, monthly, from 31.01.2026", with or without an end date); it
can be daily, weekly, monthly, yearly, or once. A planned entry is one day
the rule falls on.

- Planned entries are kept apart from the transactions (`cash_flow_planned`)
  and are in no sum and no balance. They have sums of their own on the
  "Planned and recurring" tab.
- **Nothing is booked by itself.** A planned entry whose day has passed stays
  planned and is shown as "Overdue, not booked". It becomes a transaction
  only when the person clicks "Mark as completed"; the transaction then says
  "From a planned entry" as its source. "Skip" says that it did not happen.
- A rule has one planned entry for one day (a unique index), so generating
  again, or for a longer time, adds only the days that are missing. The same
  rule cannot be saved twice.
- Days are counted from the start date, never from the day before. A monthly
  entry that starts on the 31st falls on 28.02. (29.02. in a leap year) and
  is back on the 31st in March. A yearly entry that starts on 29.02. falls on
  28.02. in other years.
- Ending a rule removes its planned entries after the end; deleting it
  removes all that are still planned. What was completed or skipped, and
  every transaction, stays.

**The dashboard** is the first tab of the page, "Overview". The figures come
from typed functions in `cash_flow_dashboard.py` (`period_range`,
`build_cash_flow_dashboard`, `category_transactions`, `dashboard_currencies`,
`upcoming_planned`), counted with `Decimal`. No total goes through an AI
prompt, and the charts draw only what was counted.

- **Filters:** this month, the last 3 months (this one included, the
  default), this year, last year, or a custom range of up to 10 years; any
  categories; any payment methods, "not stated" included. When a period has
  more than one currency, a currency is chosen. Currencies are never added.
- **Figures:**
  - **Cash received:** operating income, owner contributions, loan receipts.
  - **Cash paid:** operating expenses, private withdrawals, loan repayments.
  - **Net cash flow:** the difference between the two.
  - **Closing balance:** the balance at the end of the period, or today if
    it is not over. It is shown only with an opening balance and without a
    filter.
  - **Monthly averages:** of what was received and what was paid, over the
    whole months that have ended.
  - Internal transfers are in none of them.
- **Charts** (Altair, as on the Analytics page): operating income and
  expenses by month; net cash flow by month; cumulative net cash movement;
  expenses by category as a donut (the seven largest, the rest as "Other");
  income by category as bars. Every chart has tooltips, and "The figures as
  a table" shows the same numbers as text.
- **Drill-down:** a click on a category in a chart, or the choice under
  "Transactions of a category", lists that category's transactions of the
  period with the filters applied.
- **Planned entries** of the next 30 days, overdue ones included, are listed
  apart below the figures. They are in no figure. Showing them only creates
  the planned days, never a transaction.
- **No data is not zero.** A period without transactions shows "No
  transactions in this period", and no figure is shown as 0. Each month has a
  state:
  - **not recorded:** before the first entry or opening balance; no figure.
  - **nothing entered:** inside the records, so it counts as 0.
  - **in progress:** the current month.
  - **not yet:** a month ahead.

  Charts leave months without figures out instead of drawing 0. The page
  also says when the period starts before the records, is not over, has
  unreconciled transactions, has transactions in another currency, or is
  narrowed by a filter, and why there is no closing balance.

**Year over year.** The tab "Year over year" compares the operating cash
flow of any two years: operating income, operating expenses, and the
difference between them. Internal transfers, owner contributions, private
withdrawals, and loans are not in it. The figures come from
`compare_years` in `cash_flow_comparison.py`; every amount is a `Decimal`,
and the same data always gives the same result.

- **Two kinds of comparison, shown separately:**
  - *Same period of both years:* 1 January up to the same day and month in
    both years, by default today.
  - *Complete years:* 1 January to 31 December.

  A cutoff of 29.02. is 28.02. in a year without it, and the page says so.
- **A warning comes before the figures when the two periods are not equally
  whole.** This happens when one goes past today, or starts before the
  records do. A complete year is never compared with an incomplete one
  without that warning.
- **Differences:** the later year minus the earlier one, also in percent of
  the earlier amount (rounded half up to one decimal). If the earlier amount
  is 0 or missing, the percentage is "N/A". The percentage is taken against
  the earlier amount's size, so a negative net that improves is a gain.
- **Month by month:** income, expenses, and net in grouped bars, with a
  table. Also the operating net cash flow added up through each year.
- **By category:** each category is compared by its ID, so a category
  renamed between the years stays one row, with its former names. The
  three expense categories that grew the most (in money) are highlighted.
  A diverging bar chart shows the change of each expense category.
- **Missing or incomplete periods:** each month is "not recorded" (before
  the records start; no figure, not 0), "nothing entered" (0, named as
  possibly missing), "in progress", or "not yet".
- **Changed or deleted past entries:** the page counts the entries of each
  year that were changed or deleted after they were entered. Their history
  keeps the values before. Nothing is changed by the comparison.
- **Reports:** "Download CSV" gives every figure in one table, with "N/A"
  and the notes. "Download PDF" gives an A4 report with the warnings first,
  the tables, and a chart of the net by month. Both carry a fingerprint of
  the rows counted, so a report of changed data can be told apart.

The test data for this is `tests/cash_flow_history.py`: three years
(2024–2026) of consistent, synthetic monthly transactions that follow fixed
rules. They include a 29 February, a month with a negative net, a category
that appears only in 2026, and internal transfers and private withdrawals.

### Importing transactions from a CSV file

The **Import** tab reads past transactions from a CSV file, such as a bank
export (`cash_flow_csv.py` reads the file, `cash_flow_import.py` checks and
saves it, `cash_flow_import_ui.py` is the tab). Nothing is saved before the
person has seen every row and confirmed.

1. **Upload.** A `.csv` or `.txt` file of at most 2 MB, 5000 rows, 40
   columns, and 500 characters a cell. UTF-8 (with or without BOM) or
   Windows-1252; semicolon, comma, tab, or bar between the columns.
2. **Refused as a whole:** another file type, a binary file (PDF, ZIP or
   XLSX, Office, executable, image), a NUL byte or other control
   characters, HTML or XML (so no XML entity is ever resolved), quoting that
   does not close, a header with an empty or repeated name, or a file
   without rows. Only the file name is kept, never a path.
3. **Column mapping.** Date and amount are required; type, description,
   category, counterparty, and currency are optional. The app suggests the
   columns from German and English names ("Buchungstag", "Betrag",
   "Verwendungszweck", "Empfänger", …); each can be changed. A header line
   lower down (below a bank's notes) can be chosen.
4. **German formats.** Dates as 17.11.2026, 17.11.26, 17/11/2026, or
   2026-11-17. Amounts as 1.234,56, -1.234,56, 1.234,56- (minus at the end,
   as banks write it), with or without "€"/"EUR"; or 1,234.56 when the point
   is chosen as decimal separator (the app proposes the one the file uses).
   Without a type column, the sign gives it: above 0 is operating income,
   below 0 an operating expense. Types can be written in German or English
   ("Einnahme", "Ausgabe", "Privatentnahme", "Umbuchung", "Kaution", …),
   and as other tools name them (`owner_withdrawal`, `security_deposit`).
   Categories are found by ID, name, former name, or German alias ("Miete",
   "Material"); without one, "Other income" or "Other operating expenses" is
   used, and the row says so. Category names of the file that are not
   categories yet are listed above the table, each once, with the button
   "Add them as new categories" (`missing_categories`,
   `add_missing_categories`); nothing is added without that click.
   An optional "Account" column ("account", "Kontoart") puts a row on the
   bank account ("Bank", "Girokonto", "Geschäftskonto") or the cash box
   ("Kasse", "bar", "cash"); rows that name none take the account chosen
   for the file. A column named "Konto" or "Account number" is not taken
   for it, since it usually holds an IBAN. When the file's amounts have
   signs, a transfer below 0 went out of its account and one above 0 came
   in; a file without signs leaves the direction open. A column of signed
   amounts ("signed amount") is proposed before an unsigned one.
   An optional "Status" column ("status", "Buchungsstatus") keeps rows that
   are only planned ("planned", "geplant", "vorgemerkt", "pending", …) out:
   they need a correction, as does any row dated after today. Planned
   payments belong on the "Planned and recurring" tab.
5. **Preview and validation.** Each row is *ready*, a *possible duplicate*,
   or *needs a correction*, with the reason: a date that does not exist, an
   amount that is not one or is 0, an unknown type, a negative amount for
   income, an unknown or ambiguous category, a different number of cells,
   a planned row or a date after today,
   or text that starts like a spreadsheet formula (`=`, `+`, `@`, …). Every
   row then passes the same checks as a transaction entered by hand.
6. **Corrections.** A cell can be corrected in the preview table; the
   corrected row is checked again and marked "corrected by you". Rows can be
   left out.
7. **Duplicates.** A row is a possible duplicate if a saved transaction on
   the same account has the same type, amount, and currency within 3 days
   and the same day,
   counterparty, or description; or if the same row came earlier in the
   file; and the whole file is flagged if it was imported before (same
   SHA-256). Possible duplicates are imported only when ticked.
8. **Confirmation.** "Import" needs the tick "I checked the preview". The
   preview carries a token of the file, the choices, the corrections, and
   the saved data; if any of them changed, nothing is saved and the preview
   must be checked again. All rows are saved in one database transaction.
9. **Batch and provenance.** Each import gets an ID (`imp-…`) and is listed
   with its file name, SHA-256, size, encoding, separator, mapping, and the
   counts of rows imported and left out. Each transaction has the source
   "Imported from a CSV file", records file and line, and its history starts
   with "Import imp-…: file, line N". The app log records each import and
   rollback with the batch ID and counts only (no file name, cell, amount,
   or reason).
10. **Rollback.** An import is rolled back with a reason and a tick. Its
    transactions are deleted the usual, reversible way (with "Import imp-…
    rolled back: reason" in their history); the batch stays listed as rolled
    back. It is refused while one of its transactions pays an invoice.

**From the documents of the workspace.** Under "Import from", the tab also
offers "A bank statement or cash report in your documents"
(`cash_flow_documents.py`). The PDFs saved in the inbox are read in code, no
model: a booking is a date, its text, and an amount, on one line
("Buchungstag 16.11.2026 … -476,00") or as a table read cell by cell. An
amount with a sign says itself whether money came in or went out; one
without (a cash report with "Einnahme" and "Ausgabe" columns) is told by the
balance after it, compared with the one before ("Anfangsbestand", "Alter
Kontostand"); a booking neither tells is left out and counted, never
guessed. "Privatentnahme", "Privateinlage", and "Geldtransit" or
"Bareinzahlung" give the type; otherwise the sign does. The bookings are
written as a CSV file in memory (named after the document, `….pdf.csv`) and
go through the same preview, duplicate check, confirmation, and rollback.
A cash report ("Kassenbericht", "Kassenbuch") is imported on the cash box,
any other statement on the bank account; the account can be changed before
the import. So the 300,00 Geldtransit is saved twice, out of the cash box
and into the bank account, and neither is a duplicate of the other.
Only documents with at least one booking are offered, bank records first.
With the synthetic documents in `muster-kreativstudio-business/documents`,
the two bank statements give 13 and 10 bookings and the cash report 7, each
summing to the change of the balance the document states.

Only a business workspace imports, and only into the open one: the tables are
in its own database, so another workspace or account never sees a batch.

### Management cash-flow reports

The **Reports** tab (`cash_flow_reports.py`, `cash_flow_reports_ui.py`) gives
downloads for this year, last year, or a chosen range, made by the same code
as the dashboard:

| Report | Contents |
|---|---|
| Monthly cash flow (CSV) | Each month: state, received, paid, net, operating income, expenses and result, transfers, running net, count; totals and monthly averages |
| Annual income and expenses (CSV) | One calendar year: every income and expense category by month, subtotals, operating result, and the other movements (contributions, withdrawals, loans, transfers) |
| Expenses by category (CSV) | Total, count, share, and monthly average of each expense category |
| Year-over-year comparison (CSV, PDF) | As in the tab "Year over year" |
| Supporting documents (JSON) | Each transaction with its linked document or invoice (ID and file name), its import batch and line, and whether it rests on nothing; counts of each |
| PDF report with charts | Totals, months, categories, and a page of drawn charts (received and paid by month; expenses by category) |
| All reports (ZIP) | All of the above for the period, with a README |

**Every report says on top what it is:** "Management cash-flow report:
prepared from the transactions entered in HausKompass for internal
management use. It is not a certified accounting statement, not bookkeeping,
and not an official Anlage EÜR (Einnahmenüberschussrechnung), and it is not
tax advice." In a CSV file this is the first row (section `label`); in a PDF
it is a box on the first page and a line at the foot of every page.

A month without records has empty cells and its state, never 0. The gaps of
the dashboard (records starting later, a period not over, unreconciled
entries, other currencies) are rows of their own, and the last row names the
period, currency, day, and a fingerprint of the transactions counted. Text
that a spreadsheet would run as a formula starts with an apostrophe. The
manifest holds references only, no document text.

**Limits.** Nothing is matched to a bank account automatically, and the import
reads CSV only (no MT940, CAMT, or XLSX). The business dashboard and the
export for the tax adviser do not use the transactions yet. There is no VAT
split. A recurring entry cannot be changed, only ended and entered again;
there is no "every two weeks" or "every quarter"; and a planned entry is
completed with its planned day and amount on the page (the transaction can
be edited afterwards). The year-over-year comparison follows a renamed
category, but not a new category that took over from an old one: those stay
two rows. Its PDF and the report PDF use the standard font, so Arabic and
Cyrillic text may not show in them. An imported transaction can be edited
like any other; a rollback deletes it all the same.
