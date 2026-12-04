"""The assistant of a business workspace: its tools, their figures and sources, and its isolation."""

import json
import unittest
from datetime import date

import business_samples as samples
import contract_samples as contracts_of
import database_key  # noqa: F401  (a key for the temporary test databases)
import event_samples as events_of
import invoice_samples as invoices_of
from langchain_core.messages import AIMessage, HumanMessage
from test_business_documents import ANNA, BEN, _InboxTestCase
from test_chat_tools import ScriptedChatModel
from test_document_search import RecordingEmbeddings

from document_assistant.business_chat_tools import (
    BUSINESS_NOTES,
    contract_overview,
    deadline_overview,
    form_data,
    invoice_overview,
    spending_summary,
)
from document_assistant.business_documents import INCOMING, OUTGOING
from document_assistant.business_profile import save_profile
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.conversation_store import list_conversations, save_conversation
from document_assistant.document_search import embed_saved_documents
from document_assistant.document_store import WorkspaceAccessError, save_document
from document_assistant.invoices import PAID, list_invoices, set_payment_status
from document_assistant.library_search import library_excerpts, library_overview, search_library
from document_assistant.pii_masking import PiiMasker
from document_assistant.tool_registry import BUSINESS_TOOLS, chat_toolset

TODAY = date(2026, 12, 1)
VOCABULARY = ["finanzamt", "rechnung", "versicherung", "mietvertrag", "belege", "steuer"]
BUSINESS_TOOL_NAMES = [tool.name for tool in BUSINESS_TOOLS]
# A second supplier, with an invoice that is due in December.
OFFICE_SUPPLIER = ("Bürobedarf Muster GmbH", "Papierweg 1 · 04109 Leipzig")
OFFICE_LINES = samples.letter(
    *OFFICE_SUPPLIER,
    samples.US,
    [
        "Rechnung",
        "Rechnungsnummer: BB-2026-0990",
        "Rechnungsdatum: 20.11.2026",
        "Lieferdatum: 19.11.2026",
        "Druckerpapier und Ordner",
        "Nettobetrag: 200,00 EUR",
        "Umsatzsteuer 19 %: 38,00 EUR",
        "Gesamtbetrag: 238,00 EUR",
        "Zahlbar bis 15.12.2026",
        "USt-IdNr.: DE136695976",
    ],
)
# The documents of the workshop: invoices, a bank record, a policy with its change notice,
# a lease that requires insurance, and two letters of the tax office.
DOCUMENTS = {
    "lieferantenrechnung.pdf": invoices_of.SUPPLIER_LINES,
    "kopie.pdf": invoices_of.DUPLICATE_LINES,
    "gutschrift.pdf": invoices_of.CREDIT_NOTE_LINES,
    "buerobedarf.pdf": OFFICE_LINES,
    "kundenrechnung.pdf": invoices_of.CUSTOMER_LINES,
    "kontoauszug.pdf": invoices_of.BANK_LINES,
    "versicherungsschein.pdf": contracts_of.policy(),
    "nachtrag.pdf": contracts_of.NOTICE_LINES,
    "gewerbemietvertrag.pdf": contracts_of.lease(),
    "bescheid.pdf": events_of.tax_notice(),
    "belege-anforderung.pdf": events_of.TAX_REQUEST_LINES,
}


def _call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


class _BusinessChatTestCase(_InboxTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self.embeddings = RecordingEmbeddings(VOCABULARY)
        self.masker = PiiMasker()
        self.ids = {
            name: self._add(
                name, samples.pdf(lines), embeddings=self.embeddings, embedding_model="test-model"
            ).document.document_id
            for name, lines in DOCUMENTS.items()
        }

    def _toolset(self):
        return chat_toolset(self.embeddings, "test-model", self.masker, None, TODAY)

    def _ask(self, question: str, *replies: AIMessage):
        """Answer a question with the tools and the search of the open workspace; the model is scripted."""
        toolset = self._toolset()
        model = ScriptedChatModel(*replies)

        def retrieve() -> Retrieved:
            results = search_library(self.embeddings, "test-model", self.masker, question, today=TODAY)
            return Retrieved(library_excerpts(results, self.masker))

        answer = answer_question(
            ChatContext(
                model,
                toolset.tools,
                retrieve,
                TODAY,
                excerpts_source="the user's saved documents",
                saved_documents=library_overview(self.masker),
                tool_notes=toolset.notes,
            ),
            [HumanMessage(content=question)],
        )
        return answer, model


class InvoiceToolTests(_BusinessChatTestCase):
    def test_supplier_invoices_due_this_month_are_listed_with_their_total_and_source(self) -> None:
        found = invoice_overview(TODAY, INCOMING, "2026-12-01", "2026-12-31")

        self.assertEqual((found["count"], found["total_amount"]), (1, "238.00"))
        [invoice] = found["invoices"]
        self.assertEqual(
            (invoice["document"], invoice["supplier"], invoice["due_date"], invoice["days_until_due"]),
            ("buerobedarf.pdf", "Bürobedarf Muster GmbH", "2026-12-15", 14),
        )
        self.assertEqual(invoice["due_date_source"], {"page": 1, "passage": "Zahlbar bis 15.12.2026"})
        self.assertEqual(invoice["amount_source"], {"page": 1, "passage": "Gesamtbetrag: 238,00 EUR"})
        self.assertFalse(invoice["overdue"])
        # November: the invoice, its copy (counted once), and nothing of the credit note, which has no due date.
        november = invoice_overview(TODAY, INCOMING, "2026-11-01", "2026-11-30")
        self.assertEqual([item["document"] for item in november["invoices"]], ["kopie.pdf", "lieferantenrechnung.pdf"])
        self.assertEqual(november["total_amount"], "476.00")
        self.assertEqual(sorted(item["counted_in_totals"] for item in november["invoices"]), [False, True])
        self.assertTrue(all(item["overdue"] for item in november["invoices"]))

    def test_a_status_set_by_the_user_is_kept_apart_from_a_line_of_the_bank_record(self) -> None:
        found = invoice_overview(TODAY, INCOMING)
        supplier = next(item for item in found["invoices"] if item["document"] == "lieferantenrechnung.pdf")

        # The bank record has a line with the supplier and the amount; the status is still not known.
        self.assertEqual(supplier["payment_status"], "Payment status not known")
        self.assertFalse(supplier["payment_status_set_by_user"])
        self.assertIsNone(supplier["open_amount"])
        [line] = supplier["possible_bank_lines"]
        self.assertEqual(line["document"], "kontoauszug.pdf")
        self.assertIn("Radteile Muster GmbH -476,00", line["passage"])
        self.assertIn("It is not a bank payment.", found["note"])
        # Nothing the tool did changed the invoice.
        stored = {invoice.filename: invoice.payment_status for invoice in list_invoices()}
        self.assertEqual(set(stored.values()), {"unknown"})

    def test_customer_invoices_without_a_confirmed_payment_follow_what_the_user_confirms(self) -> None:
        unpaid = invoice_overview(TODAY, OUTGOING, payment="not_confirmed_paid")
        self.assertEqual([item["document"] for item in unpaid["invoices"]], ["kundenrechnung.pdf"])
        self.assertEqual((unpaid["total_amount"], unpaid["invoices"][0]["due_date"]), ("642.60", "2026-11-26"))
        self.assertTrue(unpaid["invoices"][0]["overdue"])

        set_payment_status(self.ids["kundenrechnung.pdf"], PAID, confirmed_by_user=True)

        self.assertEqual(invoice_overview(TODAY, OUTGOING, payment="not_confirmed_paid")["count"], 0)
        [paid] = invoice_overview(TODAY, OUTGOING, payment="marked_paid")["invoices"]
        self.assertEqual((paid["payment_status"], paid["open_amount"], paid["overdue"]), ("Paid", "0.00", False))
        with self.assertRaises(ValueError):
            invoice_overview(TODAY, "sideways")

    def test_spending_is_added_up_by_supplier_with_credit_notes_and_without_duplicates(self) -> None:
        found = spending_summary("2026-11-01", "2026-11-30")

        # 476,00 - 47,60 + 238,00; the copy of the first invoice is left out.
        self.assertEqual((found["total_gross"], found["total_net"], found["total_vat"]), ("666.40", "560.00", "106.40"))
        self.assertEqual(found["invoice_count"], 3)
        self.assertEqual(
            [(entry["supplier"], entry["gross"]) for entry in found["by_supplier"]],
            [("Radteile Muster GmbH", "428.40"), ("Bürobedarf Muster GmbH", "238.00")],
        )
        [left_out] = found["left_out_possible_duplicates"]
        self.assertIn(left_out, ("kopie.pdf", "lieferantenrechnung.pdf"))
        self.assertIn("not payments made", found["note"])
        self.assertEqual(spending_summary("2026-11-01", "2026-11-30", "bürobedarf")["total_gross"], "238.00")
        # A period without invoices is zero, not a guess.
        empty = spending_summary("2025-01-01", "2025-12-31")
        self.assertEqual((empty["invoice_count"], empty["total_gross"], empty["by_supplier"]), (0, "0.00", []))


class DeadlineAndContractToolTests(_BusinessChatTestCase):
    def test_deadlines_say_what_is_asked_by_when_and_how_the_date_came_about(self) -> None:
        found = deadline_overview(TODAY, "2026-12-01", "2026-12-31")
        by_what = {(event["what"], event["document"]): event for event in found["events"]}

        payment = by_what[("Payment to the tax office", "bescheid.pdf")]
        self.assertEqual(
            (payment["due_date"], payment["passage"], payment["page"]), ("2026-12-10", "Fällig am 10.12.2026", 1)
        )
        self.assertEqual(payment["how_the_date_came_about"], "Date stated in the document")
        request = by_what[("Reply to the tax office", "belege-anforderung.pdf")]
        self.assertEqual(request["due_date"], "2026-12-15")
        self.assertIn("Bitte reichen Sie die fehlenden Belege bis zum 15.12.2026 ein.", request["passage"])
        objection = by_what[("Objection period (Einspruch)", "bescheid.pdf")]
        self.assertEqual(objection["due_date"], "2026-12-07")
        self.assertEqual(objection["how_the_date_came_about"], "Date calculated by a legal rule")
        self.assertEqual(objection["legal_rule"], "§ 355 Abs. 1, § 122 Abs. 2 Nr. 1, § 108 Abs. 3 AO")
        self.assertTrue(objection["unsure"])
        self.assertIn(("Supplier invoice to pay", "buerobedarf.pdf"), by_what)

    def test_contracts_that_renew_are_among_the_deadlines(self) -> None:
        found = deadline_overview(TODAY, "2026-12-01", "2027-03-31")
        renewals = [event for event in found["events"] if event["document"] == "versicherungsschein.pdf"]

        self.assertIn(("Insurance renews", "2027-01-01"), {(event["what"], event["due_date"]) for event in renewals})
        renewal = next(event for event in renewals if event["what"] == "Insurance renews")
        self.assertEqual(renewal["passage"], "Vertragsablauf: 01.01.2027")

    def test_the_premium_change_is_given_with_both_documents(self) -> None:
        found = contract_overview()
        policy = next(contract for contract in found["contracts"] if contract["type"] == "Liability insurance")

        self.assertEqual(
            [document["document"] for document in policy["documents"]], ["versicherungsschein.pdf", "nachtrag.pdf"]
        )
        premium = next(change for change in policy["changes_between_versions"] if change["what"] == "Premium")
        self.assertEqual(
            (premium["before"]["value"], premium["before"]["document"], premium["before"]["passage"]),
            ("480.00", "versicherungsschein.pdf", "Jahresbeitrag: 480,00 EUR"),
        )
        self.assertEqual(
            (premium["after"]["value"], premium["after"]["document"], premium["applies_from"]),
            ("540.00", "nachtrag.pdf", "2026-07-01"),
        )
        results = [finding["result"] for finding in found["findings"]]
        self.assertEqual(results, ["Confirmed exclusion", "Potential gap", "Insufficient information"])
        for finding in found["findings"]:
            self.assertTrue(finding["sources"])
            self.assertTrue(finding["does_not_mean"])
        self.assertIn("not insurance or legal advice", found["note"])


class FormDataToolTests(_BusinessChatTestCase):
    def test_reusable_facts_have_their_sources_and_a_form_says_what_is_missing(self) -> None:
        found = form_data(TODAY, "supplier")

        iban = found["reusable_facts"]["iban"]
        self.assertEqual(
            [(value["value"], value["source"], value["confirmed_by_the_user"]) for value in iban],
            [("DE02 1203 0000 0000 2020 51", "kontoauszug.pdf", False)],
        )
        self.assertEqual(found["reusable_facts"]["owner_name"][0]["source"], "Business profile")
        fields = {field["field"]: field for field in found["form"]["fields"]}
        self.assertEqual(fields["IBAN"]["state"], "Awaiting confirmation")
        self.assertEqual((fields["Account holder"]["state"], fields["Account holder"]["value"]), ("Missing", ""))
        self.assertIn("Fill in these fields: Account holder.", found["form"]["in_the_way_of_an_export"])
        self.assertIn("Confirm these values:", " ".join(found["form"]["in_the_way_of_an_export"]))
        with self.assertRaises(ValueError):
            form_data(TODAY, "tax-return")

    def test_what_no_source_states_is_missing_with_the_document_that_would_state_it(self) -> None:
        self.workspace_id = self._second_workspace()
        save_profile(samples.PROFILE)

        found = form_data(TODAY, "claim")
        fields = {field["field"]: field for field in found["form"]["fields"]}
        self.assertEqual((fields["Policy number"]["state"], fields["Policy number"]["value"]), ("Missing", ""))
        self.assertEqual(
            fields["Policy number"]["a_document_that_would_state_it"], "the insurance policy (Versicherungsschein)"
        )
        self.assertNotIn("iban", found["reusable_facts"])
        elster = {field["field"]: field for field in form_data(TODAY, "elster")["form"]["fields"]}
        self.assertEqual(elster["Tax identification number (IdNr.)"]["value"], "")
        self.assertTrue(form_data(TODAY, "elster")["form"]["worksheet_only"])

    def _second_workspace(self) -> str:
        from document_assistant.workspaces import create_business_workspace

        return create_business_workspace(ANNA, "Zweites Geschäft").workspace_id


class ToolsetTests(_BusinessChatTestCase):
    def test_a_business_workspace_has_the_business_tools_and_personal_does_not(self) -> None:
        business = self._toolset()
        names = [tool.name for tool in business.tools]
        for name in BUSINESS_TOOL_NAMES:
            self.assertIn(name, names)
        self.assertNotIn("review_my_insurance", names)
        self.assertIn("search_saved_documents", names)
        self.assertTrue(business.notes.startswith(BUSINESS_NOTES))

        self.workspace_id = None
        personal = self._toolset()
        personal_names = [tool.name for tool in personal.tools]
        self.assertEqual([name for name in BUSINESS_TOOL_NAMES if name in personal_names], [])
        self.assertIn("review_my_insurance", personal_names)
        self.assertNotIn("business workspace", personal.notes)

    def test_the_instructions_keep_status_and_payment_apart_and_rule_out_conclusions(self) -> None:
        for phrase in (
            "nothing of the user's Personal workspace is available",
            "Never add, subtract, or compare amounts or dates yourself",
            "not a payment seen at the bank",
            "Never mark anything as paid",
            "name the document or the entry that would be needed",
            "Do not draw tax or legal conclusions",
            "Cite for every figure and fact the document and page",
        ):
            self.assertIn(phrase, BUSINESS_NOTES)

    def test_tool_results_reach_the_model_masked(self) -> None:
        tools = {tool.name: tool for tool in self._toolset().tools}

        result = tools["business_form_data"].invoke({"form": "supplier"})

        self.assertNotIn("DE02 1203 0000 0000 2020 51", result)
        self.assertNotIn("werkstatt@beispiel-fahrrad.example", result)
        self.assertIn("DE02 1203 0000 0000 2020 51", self.masker.unmask(result))
        # Still the data it was: the model can read it.
        self.assertIn("reusable_facts", json.loads(result))


class AnswerTests(_BusinessChatTestCase):
    def test_a_german_question_is_answered_from_the_tool_with_its_figures_and_citation(self) -> None:
        answer, model = self._ask(
            "Welche Lieferantenrechnungen sind im Dezember fällig?",
            _call("list_business_invoices", direction="incoming", due_from="2026-12-01", due_to="2026-12-31"),
            AIMessage(
                content="Im Dezember ist eine Lieferantenrechnung fällig: BB-2026-0990 über 238,00 EUR, "
                "zahlbar bis 15.12.2026 (buerobedarf.pdf, Seite 1). Eine Zahlung ist nicht bestätigt."
            ),
        )

        [call] = answer.tool_calls
        self.assertEqual((call.name, call.failed), ("list_business_invoices", False))
        result = json.loads(self.masker.unmask(call.result))
        self.assertEqual((result["count"], result["total_amount"]), (1, "238.00"))
        self.assertIn("238,00 EUR", answer.text)
        # The date and the amount come from the tool result, and the answer names its document.
        self.assertEqual(answer.unverified_dates, [])
        self.assertFalse(answer.missing_citation)
        # The model was given the business instructions and the tool result.
        self.assertIn("This is a business workspace of a German Einzelunternehmen.", model.received[0][0].content)
        self.assertIn('"total_amount": "238.00"', model.received[1][-1].content)

    def test_an_english_question_about_the_tax_office_gets_the_letter_and_its_deadline(self) -> None:
        answer, model = self._ask(
            "What does the Finanzamt letter request?",
            _call("list_business_deadlines", from_date="2026-12-01", to_date="2026-12-31"),
            AIMessage(
                content="The tax office asks you to hand in the missing receipts by 15.12.2026 "
                "(belege-anforderung.pdf, page 1)."
            ),
        )

        # The search of the workspace's documents found the letters of the tax office.
        excerpts = "\n".join(answer.sources)
        self.assertIn("belege-anforderung.pdf", excerpts)
        self.assertIn("Bitte reichen Sie die fehlenden Belege bis zum 15.12.2026 ein.", self.masker.unmask(excerpts))
        self.assertEqual(answer.unverified_dates, [])
        self.assertFalse(answer.missing_citation)
        self.assertIn("2026-12-15", answer.tool_calls[0].result)

    def test_a_date_no_document_or_tool_states_is_flagged(self) -> None:
        answer, _ = self._ask(
            "Until when must I pay the VAT?",
            AIMessage(content="You must pay by 24.12.2026 (bescheid.pdf, page 1)."),
        )

        self.assertEqual(answer.unverified_dates, ["24.12.2026"])

    def test_a_total_comes_from_the_tool_and_not_from_the_model(self) -> None:
        answer, _ = self._ask(
            "How much did I spend on supplies in November?",
            _call("sum_business_spending", from_date="2026-11-01", to_date="2026-11-30"),
            AIMessage(
                content="Suppliers invoiced 666,40 EUR gross in November: Radteile Muster GmbH 428,40 EUR "
                "(lieferantenrechnung.pdf and gutschrift.pdf, page 1) and Bürobedarf Muster GmbH 238,00 EUR "
                "(buerobedarf.pdf, page 1). These are invoiced amounts, not confirmed payments."
            ),
        )

        result = json.loads(self.masker.unmask(answer.tool_calls[0].result))
        self.assertEqual(result["total_gross"], "666.40")
        self.assertFalse(answer.missing_citation)


class IsolationTests(_BusinessChatTestCase):
    def test_nothing_of_the_personal_workspace_is_searched_or_listed(self) -> None:
        self.workspace_id = None
        save_document("privat", "private-steuer.pdf", "tax", "", samples.pdf(["Finanzamt privat", "Steuer 2026"]))
        embed_saved_documents(self.embeddings, "test-model")
        self.assertIn("private-steuer.pdf", library_overview(self.masker))

        self.workspace_id = self.business.workspace_id
        results = search_library(self.embeddings, "test-model", self.masker, "Finanzamt Steuer", today=TODAY)
        self.assertTrue(results)
        self.assertNotIn("private-steuer.pdf", [result["document"] for result in results])
        self.assertNotIn("private-steuer.pdf", library_overview(self.masker))
        tools = {tool.name: tool for tool in self._toolset().tools}
        self.assertNotIn("private-steuer.pdf", tools["search_saved_documents"].invoke({"query": "Finanzamt"}))
        # And the other way round: Personal sees no business document and has no business data.
        self.workspace_id = None
        personal = search_library(self.embeddings, "test-model", self.masker, "Rechnung", today=TODAY)
        self.assertEqual({result["document"] for result in personal}, {"private-steuer.pdf"})
        self.assertEqual(invoice_overview(TODAY)["count"], 0)

    def test_another_account_is_refused_before_anything_is_searched(self) -> None:
        self.user = BEN
        searched = len(self.embeddings.received)

        with self.assertRaises(WorkspaceAccessError):
            self._toolset()
        for read in (invoice_overview, deadline_overview):
            with self.assertRaises(WorkspaceAccessError):
                read(TODAY)
        with self.assertRaises(WorkspaceAccessError):
            contract_overview()
        with self.assertRaises(WorkspaceAccessError):
            search_library(self.embeddings, "test-model", self.masker, "Rechnung", today=TODAY)
        self.assertEqual(len(self.embeddings.received), searched)

    def test_a_conversation_is_recorded_in_the_workspace_it_was_held_in(self) -> None:
        messages = [
            {"role": "user", "content": "Which supplier invoices are due this month?"},
            {"role": "assistant", "content": "One: BB-2026-0990 (buerobedarf.pdf, page 1)."},
        ]
        save_conversation("business-chat", "library", "Saved documents", messages)

        [stored] = list_conversations()
        self.assertEqual(stored.conversation_id, "business-chat")
        self.assertEqual(stored.messages[0]["content"], "Which supplier invoices are due this month?")
        self.workspace_id = None
        self.assertEqual(list_conversations(), [])
        self.user, self.workspace_id = BEN, self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            list_conversations()


if __name__ == "__main__":
    unittest.main()
