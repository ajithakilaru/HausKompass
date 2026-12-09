"""Business contracts and insurance: what is read, versions, and the findings with their citations."""

import io
import json
import unittest
import zipfile
from decimal import Decimal
from unittest import mock

import business_samples as samples
import contract_samples as contracts_of
import database_key  # noqa: F401  (a key for the temporary test databases)
import event_samples as events_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN, _InboxTestCase

from document_assistant import contract_reading, database
from document_assistant.account_data import export_account
from document_assistant.business_classifier import classify_text
from document_assistant.business_documents import (
    COMMERCIAL_RENT,
    CONTRACT,
    LIABILITY_INSURANCE,
    OTHER,
    PROPERTY_INSURANCE,
    SUBSCRIPTION,
    UNKNOWN_DIRECTION,
    delete_business_document,
    get_business_document,
    review_business_document,
)
from document_assistant.business_profile import save_profile
from document_assistant.contract_reading import _COSTS, amounts_in, costs_in, covers_in, risks_in, sync_contracts
from document_assistant.contracts import (
    ADDED,
    BUSINESS_LIABILITY,
    CHANGE_NOTICE,
    CHANGED,
    COST,
    DATE,
    DEDUCTIBLE,
    EXCLUSION,
    GENERAL,
    INCLUDED,
    LEASE,
    LIABILITY,
    LIMIT,
    NOT_STATED,
    NOW_EXCLUDED,
    ORIGINAL,
    OTHER_RISK,
    PARTY,
    PROFESSIONAL_LIABILITY,
    PROPERTY,
    REFERENCE,
    REQUIREMENT,
    SERVICE,
    SUBSCRIBED,
    TERM,
    Contract,
    covers_match,
    list_contracts,
    list_records,
    read_versions,
)
from document_assistant.coverage_checks import (
    BELOW,
    CONFIRMED_EXCLUSION,
    EXCLUDED,
    EXISTS,
    INSUFFICIENT,
    MET,
    NAMED,
    NO_GAP,
    NO_POLICY,
    NOTES,
    NOTICE_ALONE,
    OVERLAP,
    POSSIBLE_OVERLAP,
    POTENTIAL_GAP,
    STATUS_LABELS,
    Finding,
    counts,
    coverage_findings,
    describe,
)
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    user_database_path,
    workspace_database_path,
)
from document_assistant.schema_rollback import rollback_database, schema_version

LEASE_CLAUSE = (
    "Der Mieter ist verpflichtet, eine Betriebshaftpflichtversicherung mit einer Deckungssumme "
    "von mindestens 5.000.000,00 EUR für Personen- und Sachschäden abzuschließen."
)


class _ContractTestCase(_InboxTestCase):
    def _put(self, name: str, lines: list[str]) -> str:
        return self._add(name, samples.pdf(lines)).document.document_id

    def _contract(self, contract_type: str) -> Contract:
        [contract] = [contract for contract in list_contracts() if contract.contract_type == contract_type]
        return contract

    def _findings(self, profile=samples.PROFILE) -> list[Finding]:
        return coverage_findings(list_contracts(), profile)

    def _three(self) -> None:
        """The policy, its change notice, and the lease with the insurance clause."""
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self._put("nachtrag.pdf", contracts_of.NOTICE_LINES)
        self._put("gewerbemietvertrag.pdf", contracts_of.lease())


class ReadingTests(_ContractTestCase):
    def test_a_policy_gives_parties_dates_costs_limits_deductible_and_exclusions_with_their_lines(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy())
        policy = self._contract(LIABILITY)

        def value(kind: str, name: str = "") -> str:
            held = policy.first(kind, name)
            assert held is not None, (kind, name)
            return held.fact.value

        self.assertEqual(value(PARTY, "insurer"), "Muster Versicherung AG")
        self.assertEqual(value(PARTY, "policyholder"), "Beispiel Fahrradwerkstatt")
        self.assertEqual(value(REFERENCE, "Policy number"), "BHV-2026-4711")
        self.assertEqual((value(DATE, "start"), value(DATE, "end")), ("2026-01-01", "2027-01-01"))
        self.assertEqual((value(TERM, "renewal"), value(TERM, "notice_period")), ("ein Jahr", "3 Monate"))
        premium = policy.first(COST, "premium")
        assert premium is not None
        self.assertEqual((premium.fact.value, premium.fact.period), ("480.00", "yearly"))
        self.assertEqual(policy.covers, [BUSINESS_LIABILITY])
        self.assertEqual(
            {held.fact.name: held.fact.value for held in policy.of(LIMIT)},
            {
                "personal_injury": "3000000.00",
                "property_damage": "3000000.00",
                "financial_loss": "100000.00",
                "rented_property": "300000.00",
            },
        )
        self.assertEqual(value(DEDUCTIBLE), "250.00")
        self.assertEqual(
            [(held.fact.name, held.fact.value) for held in policy.of(EXCLUSION)],
            [(OTHER_RISK, "- Schäden durch Asbest"), ("environmental", "- Umweltschäden")],
        )
        # Every fact names its document, page, and line.
        for held in policy.stated:
            self.assertEqual((held.source.filename, held.fact.page), ("versicherungsschein.pdf", 1))
            self.assertTrue(held.fact.quote)
        limit = policy.first(LIMIT, "rented_property")
        assert limit is not None
        self.assertEqual(limit.fact.quote, "Mietsachschäden an gemieteten Räumen: 300.000,00 EUR")

    def test_a_lease_gives_its_costs_and_what_it_requires_and_no_limit_of_its_own(self) -> None:
        document_id = self._put("gewerbemietvertrag.pdf", contracts_of.lease())
        lease = self._contract(LEASE)

        document = get_business_document(document_id)
        assert document is not None
        # The insurance clause does not make the lease a policy.
        self.assertEqual(document.category, COMMERCIAL_RENT)
        self.assertEqual(
            {held.fact.name: held.fact.value for held in lease.of(PARTY)},
            {"landlord": "Immobilien Muster KG", "tenant": "Jonas Beispiel, Beispiel Fahrradwerkstatt"},
        )
        self.assertEqual(
            {held.fact.name: (held.fact.value, held.fact.period) for held in lease.of(COST)},
            {"rent": ("1200.00", "monthly"), "service_charges": ("250.00", "monthly"), "deposit": ("3600.00", "once")},
        )
        requirements = [held.fact for held in lease.of(REQUIREMENT)]
        self.assertEqual(
            [(fact.name, fact.value, fact.risks, fact.party) for fact in requirements],
            [
                (BUSINESS_LIABILITY, "5000000.00", ("personal_injury", "property_damage"), "tenant"),
                # "Die Versicherung muss ..." goes on about the insurance named before.
                (BUSINESS_LIABILITY, "", ("rented_property",), "tenant"),
                ("glass", "", (), "tenant"),
            ],
        )
        # The clause that runs over two lines is cited whole.
        self.assertEqual(requirements[0].quote, LEASE_CLAUSE)
        # The 5.000.000 EUR is what the lease asks for, not a limit or a cost of the lease.
        self.assertEqual(lease.of(LIMIT), [])
        self.assertNotIn("5000000.00", [held.fact.value for held in lease.of(COST)])

    def test_commercial_property_insurance_is_its_own_category(self) -> None:
        document_id = self._put("inhaltsversicherung.pdf", contracts_of.PROPERTY_LINES)
        document = get_business_document(document_id)
        assert document is not None
        self.assertEqual(document.category, PROPERTY_INSURANCE)
        self.assertGreaterEqual(document.confidence, 0.6)
        policy = self._contract(PROPERTY)

        self.assertEqual(policy.covers, ["contents", "glass"])
        self.assertEqual([(held.fact.name, held.fact.value) for held in policy.of(LIMIT)], [(GENERAL, "80000.00")])
        self.assertEqual({held.fact.name for held in policy.of(INCLUDED)}, {"fire", "water", "burglary"})
        self.assertEqual([held.fact.name for held in policy.of(EXCLUSION)], ["natural_hazards"])
        deductible, premium = policy.first(DEDUCTIBLE), policy.first(COST, "premium")
        assert deductible is not None and premium is not None
        self.assertEqual(deductible.fact.value, "10 %")
        self.assertEqual((premium.fact.value, premium.fact.period), ("96.00", "quarterly"))

    def test_a_service_contract_and_a_software_subscription_give_terms_and_recurring_costs(self) -> None:
        service_id = self._put("dienstleistungsvertrag.pdf", contracts_of.SERVICE_LINES)
        software_id = self._put("software-abo.pdf", contracts_of.SOFTWARE_LINES)
        categories = {
            document_id: document.category
            for document_id in (service_id, software_id)
            if (document := get_business_document(document_id))
        }
        self.assertEqual(categories, {service_id: CONTRACT, software_id: SUBSCRIPTION})

        service, software = self._contract(SERVICE), self._contract(SUBSCRIBED)
        self.assertEqual(
            {held.fact.name: held.fact.value for held in service.of(PARTY)},
            {"client": "Beispiel Fahrradwerkstatt", "contractor": "Buchhaltung Muster GmbH"},
        )
        fee = service.first(COST, "fee")
        assert fee is not None
        self.assertEqual((fee.fact.value, fee.fact.period), ("180.00", "monthly"))
        self.assertEqual(
            {held.fact.name: held.fact.value for held in service.of(TERM)},
            {"notice_period": "3 Monate", "minimum_term": "12 Monate"},
        )
        self.assertEqual(
            {held.fact.name: held.fact.value for held in software.of(TERM)},
            {"notice_period": "1 Monat", "renewal": "12 Monate", "minimum_term": "12 Monate"},
        )
        price = software.first(COST, "fee")
        assert price is not None
        self.assertEqual(
            (price.fact.value, price.fact.period, price.fact.quote), ("49.00", "monthly", "Preis monatlich: 49,00 EUR")
        )
        number = software.number
        assert number is not None
        self.assertEqual(number.fact.value, "ABO-2026-551")

    def test_what_a_document_does_not_state_is_not_made_up(self) -> None:
        self._put("versicherung.pdf", events_of.insurance(price=False))
        policy = self._contract(LIABILITY)

        # This policy names no limit, no deductible, no exclusion, no premium, and no start.
        for kind in (LIMIT, DEDUCTIBLE, EXCLUSION, COST, INCLUDED):
            self.assertEqual(policy.of(kind), [], kind)
        self.assertIsNone(policy.first(DATE, "start"))
        self.assertIsNotNone(policy.first(DATE, "end"))

    def test_words_are_read_only_where_they_mean_insurance(self) -> None:
        # The duties of a policyholder are not an insurance requirement of a contract.
        policy = [*contracts_of.policy(), "Der Versicherungsnehmer ist verpflichtet, die Versicherung zu unterhalten."]
        self._put("versicherungsschein.pdf", policy)
        self.assertEqual(self._contract(LIABILITY).of(REQUIREMENT), [])
        # "Ausgeschlossen" in a contract is not an exclusion of a policy.
        service = [*contracts_of.SERVICE_LINES, "§ 5 Die Haftung für leichte Fahrlässigkeit ist ausgeschlossen."]
        self._put("dienstleistungsvertrag.pdf", service)
        self.assertEqual(self._contract(SERVICE).of(EXCLUSION), [])

    def test_a_line_with_rent_and_service_charges_gives_each_its_own_amount(self) -> None:
        lease = _COSTS["lease"]
        # The sum at the end is no cost; "Nebenkosten" is not the rent before it.
        self.assertEqual(
            costs_in(lease, "§ 3 Miete monatlich: 420,00 EUR zuzüglich 80,00 EUR Nebenkosten, zusammen 500,00 EUR."),
            [("rent", Decimal("420.00")), ("service_charges", Decimal("80.00"))],
        )
        self.assertEqual(costs_in(lease, "Miete, monatlich: 1.200,00 EUR"), [("rent", Decimal("1200.00"))])
        self.assertEqual(
            costs_in(lease, "Nebenkosten: siehe Anlage, 80,00 EUR"), [("service_charges", Decimal("80.00"))]
        )
        self.assertEqual(costs_in(lease, "Zusammen: 500,00 EUR"), [])

    def test_amounts_risks_and_kinds_of_insurance_are_read_from_a_line(self) -> None:
        self.assertEqual(amounts_in("Deckungssumme: 5 Mio. EUR pauschal"), [Decimal("5000000.00")])
        self.assertEqual(
            amounts_in("3.000.000 EUR je Schaden, höchstens 6.000.000,00 €"),
            [Decimal("3000000.00"), Decimal("6000000.00")],
        )
        self.assertEqual(amounts_in("Selbstbehalt EUR 250,00"), [Decimal("250.00")])
        self.assertEqual(amounts_in("§ 12 Versicherungen, 3 Monate"), [])
        self.assertEqual(risks_in("Personen- und Sachschäden"), ["personal_injury", "property_damage"])
        # Damage to rented premises is not also "Sachschäden".
        self.assertEqual(risks_in("Mietsachschäden"), ["rented_property"])
        self.assertEqual(covers_in("eine Betriebshaftpflichtversicherung"), [BUSINESS_LIABILITY])
        self.assertEqual(covers_in("Berufs- oder Vermögensschadenhaftpflicht"), [PROFESSIONAL_LIABILITY])
        self.assertTrue(covers_match("any_liability", BUSINESS_LIABILITY))
        self.assertFalse(covers_match(PROFESSIONAL_LIABILITY, BUSINESS_LIABILITY))
        self.assertFalse(covers_match("glass", BUSINESS_LIABILITY))

    def test_a_contract_named_in_its_title_is_classified_as_one(self) -> None:
        found = classify_text("\n".join(contracts_of.SERVICE_LINES), "vertrag.pdf")
        self.assertEqual(found.category, CONTRACT)
        self.assertGreaterEqual(found.confidence, 0.6)


class VersionTests(_ContractTestCase):
    def test_a_change_notice_is_a_later_version_of_its_policy_and_its_changes_are_listed(self) -> None:
        # Added in the wrong order: the versions are ordered by the day they apply from.
        self._put("nachtrag.pdf", contracts_of.NOTICE_LINES)
        self._put("versicherungsschein.pdf", contracts_of.policy())
        policy = self._contract(LIABILITY)

        self.assertEqual(
            [(version.filename, version.document_kind) for version in policy.versions],
            [("versicherungsschein.pdf", ORIGINAL), ("nachtrag.pdf", CHANGE_NOTICE)],
        )
        changes = {
            (change.new or change.old).fact.name: (  # type: ignore[union-attr]
                change.what,
                change.old.fact.value if change.old else None,
                change.new.fact.value if change.new else None,
            )
            for change in policy.changes
        }
        self.assertEqual(
            changes,
            {
                "premium": (CHANGED, "480.00", "540.00"),
                "deductible": (CHANGED, "250.00", "500.00"),
                "rented_property": (
                    NOW_EXCLUDED,
                    "300000.00",
                    "Mietsachschäden sind ab dem 01.07.2026 nicht mehr versichert.",
                ),
            },
        )
        for change in policy.changes:
            self.assertEqual(change.version.filename, "nachtrag.pdf")
            assert change.old is not None and change.new is not None
            self.assertEqual(
                (change.old.source.filename, change.new.source.filename), ("versicherungsschein.pdf", "nachtrag.pdf")
            )
        # What stands now: the notice's values, and everything it does not mention as before.
        premium, about = policy.first(COST, "premium"), policy.about("rented_property")
        assert premium is not None and about is not None
        self.assertEqual((premium.fact.value, premium.source.filename), ("540.00", "nachtrag.pdf"))
        self.assertEqual((about.fact.kind, about.source.filename), (EXCLUSION, "nachtrag.pdf"))
        limit = policy.first(LIMIT, "personal_injury")
        assert limit is not None
        self.assertEqual((limit.fact.value, limit.source.filename), ("3000000.00", "versicherungsschein.pdf"))
        self.assertEqual(policy.versions[1].applies_from.isoformat(), "2026-07-01")  # type: ignore[union-attr]

    def test_a_new_policy_replaces_the_one_before_and_says_what_it_no_longer_states(self) -> None:
        self._put("versicherungsschein-2026.pdf", contracts_of.policy())
        renewed = [
            line.replace("15.12.2025", "15.12.2026")
            .replace("01.01.2027", "01.01.2028")
            .replace("01.01.2026", "01.01.2027")
            for line in contracts_of.policy(limit="5.000.000,00 EUR")
            if "Vermögensschäden" not in line
        ]
        self._put("versicherungsschein-2027.pdf", renewed)
        policy = self._contract(LIABILITY)

        self.assertEqual([version.document_kind for version in policy.versions], [ORIGINAL, ORIGINAL])
        found = {
            ((change.new or change.old).fact.kind, (change.new or change.old).fact.name): change.what  # type: ignore[union-attr]
            for change in policy.changes
        }
        self.assertEqual(
            found,
            {
                (LIMIT, "personal_injury"): CHANGED,
                (LIMIT, "property_damage"): CHANGED,
                (LIMIT, "financial_loss"): NOT_STATED,
            },
        )
        self.assertIsNone(policy.about("financial_loss"))

    def test_contracts_without_a_number_stay_apart_and_a_notice_can_add_something(self) -> None:
        without_number = [line for line in contracts_of.policy() if "Versicherungsschein-Nr." not in line]
        self._put("ohne-nummer.pdf", without_number)
        notice = [*contracts_of.NOTICE_LINES, "Schlüsselverlust: 50.000,00 EUR"]
        self._put("nachtrag.pdf", notice)
        self._put("versicherungsschein.pdf", contracts_of.policy())

        contracts = [contract for contract in list_contracts() if contract.contract_type == LIABILITY]
        self.assertEqual(sorted(len(contract.versions) for contract in contracts), [1, 2])
        [numbered] = [contract for contract in contracts if len(contract.versions) == 2]
        added = [change for change in numbered.changes if change.what == ADDED]
        self.assertEqual(
            [(change.new.fact.name, change.new.fact.value) for change in added if change.new],
            [("key_loss", "50000.00")],
        )


class FindingTests(_ContractTestCase):
    def test_the_policy_its_change_notice_and_the_lease_give_three_findings_with_citations(self) -> None:
        self._three()
        findings = self._findings()

        self.assertEqual([finding.status for finding in findings], [CONFIRMED_EXCLUSION, POTENTIAL_GAP, INSUFFICIENT])
        excluded, gap, missing = findings

        # The lease requires rented premises to be insured; the change notice excludes them.
        self.assertEqual(
            (excluded.outcome, excluded.cover, excluded.risks), (EXCLUDED, BUSINESS_LIABILITY, ("rented_property",))
        )
        self.assertEqual(
            [(citation.filename, citation.page, citation.quote) for citation in excluded.citations],
            [
                ("gewerbemietvertrag.pdf", 1, "Die Versicherung muss Mietsachschäden einschließen."),
                ("nachtrag.pdf", 1, "Mietsachschäden sind ab dem 01.07.2026 nicht mehr versichert."),
            ],
        )
        # The lease requires 5 million; the policy states 3 million.
        self.assertEqual(
            (gap.outcome, gap.required, gap.stated, gap.risks),
            (BELOW, "5.000.000,00 EUR", "3.000.000,00 EUR", ("personal_injury", "property_damage")),
        )
        self.assertEqual(
            [(citation.filename, citation.quote) for citation in gap.citations],
            [
                ("gewerbemietvertrag.pdf", LEASE_CLAUSE),
                ("versicherungsschein.pdf", "Personen- und Sachschäden: 3.000.000,00 EUR"),
            ],
        )
        # The lease requires a glass insurance; none is among the documents.
        self.assertEqual((missing.outcome, missing.cover), (NO_POLICY, "glass"))
        self.assertEqual([citation.filename for citation in missing.citations], ["gewerbemietvertrag.pdf"])
        for finding in findings:
            self.assertTrue(finding.from_requirement)
            # The tenant of the lease is the business of the profile.
            self.assertFalse(finding.party_unsure)
        self.assertEqual(
            counts(findings),
            {CONFIRMED_EXCLUSION: 1, POTENTIAL_GAP: 1, POSSIBLE_OVERLAP: 0, INSUFFICIENT: 1, NO_GAP: 0},
        )

    def test_findings_say_what_documents_state_and_never_a_verdict(self) -> None:
        self._three()
        text = " ".join(line for finding in self._findings() for line in describe(finding))

        self.assertIn(
            "Required by the contract: Business liability insurance (Betriebshaftpflicht), at least "
            "5.000.000,00 EUR for Personal injury (Personenschäden), Property damage (Sachschäden)",
            text,
        )
        self.assertIn("The policy states 3.000.000,00 EUR, which is less than the contract requires.", text)
        self.assertIn("A policy document states an exclusion that names: Damage to rented premises", text)
        self.assertIn("No policy of this kind is among the documents of this workspace.", text)
        # Each result comes with what it does not mean.
        self.assertEqual(set(NOTES), set(STATUS_LABELS))
        self.assertIn("It is not a finding that you are underinsured", NOTES[POTENTIAL_GAP])
        self.assertIn("does not mean that a policy is missing", NOTES[INSUFFICIENT])
        self.assertIn("This does not confirm that you are covered.", NOTES[NO_GAP])
        self.assertIn("which this comparison does not judge", NOTES[CONFIRMED_EXCLUSION])
        for claim in ("you are not insured", "you are not covered", "you must", "illegal", "breach"):
            self.assertNotIn(claim, (text + " ".join(NOTES.values())).lower())

    def test_before_the_change_notice_the_rented_premises_are_named_as_insured(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self._put("gewerbemietvertrag.pdf", contracts_of.lease(glass=False))

        gap, named = self._findings()
        self.assertEqual((gap.status, named.status), (POTENTIAL_GAP, NO_GAP))
        self.assertEqual((named.outcome, named.risks), (NAMED, ("rented_property",)))
        self.assertEqual(named.citations[1].quote, "Mietsachschäden an gemieteten Räumen: 300.000,00 EUR")

    def test_a_policy_that_states_the_required_amount_has_no_identified_gap(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy(limit="5.000.000,00 EUR"))
        self._put("gewerbemietvertrag.pdf", contracts_of.lease(glass=False))

        findings = self._findings()
        self.assertEqual([finding.status for finding in findings], [NO_GAP, NO_GAP])
        self.assertEqual((findings[0].outcome, findings[0].stated), (MET, "5.000.000,00 EUR"))

    def test_a_lease_that_says_the_tenant_holds_an_amount_is_compared_with_the_policys_own_sum(self) -> None:
        clause = "§ 12 Der Mieter hält eine Betriebshaftpflichtversicherung über mindestens 5.000.000,00 EUR."
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self._put("gewerbemietvertrag.pdf", [*contracts_of.lease(glass=False)[:12], clause])

        [gap] = self._findings()

        # No risk is named: the policy's own sum (3 million), not a sub-limit such as 100,000 EUR.
        self.assertEqual(
            (gap.status, gap.outcome, gap.required, gap.stated, gap.risks),
            (POTENTIAL_GAP, BELOW, "5.000.000,00 EUR", "3.000.000,00 EUR", ()),
        )
        self.assertEqual(gap.citations[0].quote, clause)
        # An insurer's own policy saying what it "hält" is no requirement.
        self._put("versicherungsschein-2.pdf", [*contracts_of.policy("BHV-2026-9999"), "Der Versicherer hält ..."])
        # (Two liability policies are a possible overlap, which is not a requirement.)
        self.assertEqual(len([finding for finding in self._findings() if finding.from_requirement]), 1)

    def test_a_requirement_without_any_policy_is_insufficient_information_not_a_gap(self) -> None:
        self._put("gewerbemietvertrag.pdf", contracts_of.lease())

        findings = self._findings()
        self.assertEqual({(finding.status, finding.outcome) for finding in findings}, {(INSUFFICIENT, NO_POLICY)})
        self.assertEqual([finding.cover for finding in findings], [BUSINESS_LIABILITY, BUSINESS_LIABILITY, "glass"])

    def test_a_property_policy_with_glass_meets_the_glass_clause_which_names_nothing_to_compare(self) -> None:
        self._put("gewerbemietvertrag.pdf", contracts_of.lease())
        self._put("inhaltsversicherung.pdf", contracts_of.PROPERTY_LINES)

        [glass] = [finding for finding in self._findings() if finding.cover == "glass"]
        self.assertEqual((glass.status, glass.outcome), (NO_GAP, EXISTS))
        self.assertEqual(
            [citation.filename for citation in glass.citations], ["gewerbemietvertrag.pdf", "inhaltsversicherung.pdf"]
        )

    def test_two_policies_of_one_kind_with_different_numbers_are_a_possible_overlap(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self._put("zweite-police.pdf", contracts_of.policy("AS-99-12", insurer=contracts_of.OTHER_INSURER))
        # The notice has the first policy's number: a version, not a second policy.
        self._put("nachtrag.pdf", contracts_of.NOTICE_LINES)
        # A property policy is another kind.
        self._put("inhaltsversicherung.pdf", contracts_of.PROPERTY_LINES)

        [overlap] = self._findings()
        self.assertEqual(
            (overlap.status, overlap.outcome, overlap.cover), (POSSIBLE_OVERLAP, OVERLAP, BUSINESS_LIABILITY)
        )
        self.assertEqual(
            {citation.filename for citation in overlap.citations}, {"versicherungsschein.pdf", "zweite-police.pdf"}
        )
        self.assertFalse(overlap.from_requirement)

    def test_policies_one_after_the_other_do_not_overlap(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy())
        later = [
            line.replace("01.01.2027", "01.01.2029").replace("01.01.2026", "01.02.2027")
            for line in contracts_of.policy("AS-99-12", insurer=contracts_of.OTHER_INSURER)
        ]
        self._put("folgepolice.pdf", later)

        self.assertEqual(self._findings(), [])

    def test_a_change_notice_without_its_policy_is_a_missing_document(self) -> None:
        self._put("nachtrag.pdf", contracts_of.NOTICE_LINES)

        [finding] = self._findings()
        self.assertEqual(
            (finding.status, finding.outcome, finding.reference), (INSUFFICIENT, NOTICE_ALONE, "BHV-2026-4711")
        )
        self.assertTrue(self._contract(LIABILITY).only_notices)
        self.assertIn("refers to BHV-2026-4711", describe(finding)[0])

    def test_a_clause_that_obliges_the_other_party_is_not_compared_unless_the_parties_are_unknown(self) -> None:
        self._put("dienstleistungsvertrag.pdf", contracts_of.SERVICE_LINES)
        [clause] = self._contract(SERVICE).of(REQUIREMENT)
        self.assertEqual((clause.fact.name, clause.fact.party), (PROFESSIONAL_LIABILITY, "contractor"))

        # The workshop is the client; the accountant must be insured.
        self.assertEqual(self._findings(), [])
        # Without a profile the app cannot know which party the business is, and says so.
        [unsure] = self._findings(profile=None)
        self.assertEqual((unsure.status, unsure.party_unsure), (INSUFFICIENT, True))
        self.assertIn("The app could not tell which party this clause obliges.", describe(unsure)[-1])


class StorageTests(_ContractTestCase):
    def test_contracts_stay_in_the_workspace_of_their_documents(self) -> None:
        self._three()
        self.assertEqual(len(list_contracts()), 2)
        business_file = workspace_database_path(ANNA, self.business.workspace_id)
        self.assertEqual(len(list_records(business_file)), 3)

        self.workspace_id = None
        self.assertEqual((sync_contracts(), list_contracts()), (0, []))
        self.workspace_id = create_second(self)
        self.assertEqual(list_contracts(), [])
        self.user, self.workspace_id = BEN, None
        self.assertEqual(list_contracts(), [])
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            list_contracts()
        with self.assertRaises(WorkspaceAccessError):
            sync_contracts()

    def test_a_record_goes_with_its_document_and_follows_its_category(self) -> None:
        policy_id = self._put("versicherungsschein.pdf", contracts_of.policy())
        notice_id = self._put("nachtrag.pdf", contracts_of.NOTICE_LINES)
        self.assertEqual(len(self._contract(LIABILITY).versions), 2)

        delete_business_document(policy_id)
        self.assertEqual([version.filename for version in self._contract(LIABILITY).versions], ["nachtrag.pdf"])
        self.assertEqual(set(read_versions()), {notice_id})
        # Set to a category that is no contract: no longer listed. Set back: listed again.
        review_business_document(notice_id, OTHER, UNKNOWN_DIRECTION)
        self.assertEqual(list_contracts(), [])
        review_business_document(notice_id, LIABILITY_INSURANCE, UNKNOWN_DIRECTION)
        self.assertEqual(len(list_contracts()), 1)

    def test_documents_are_read_once_and_again_when_the_rules_change(self) -> None:
        other_id = self._put("notiz.pdf", ["SYNTHETISCH", "Notiz ohne besonderen Inhalt"])
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self.assertEqual(sync_contracts(), 0)

        # A person sets a document to a contract category: it is read then.
        review_business_document(other_id, CONTRACT, UNKNOWN_DIRECTION)
        self.assertEqual((sync_contracts(), sync_contracts()), (1, 0))
        self.assertEqual(len(list_contracts()), 2)
        with (
            mock.patch.object(contract_reading, "READER_VERSION", 99),
            mock.patch("document_assistant.contracts.READER_VERSION", 99),
        ):
            self.assertEqual((sync_contracts(), sync_contracts()), (2, 0))
        self.assertEqual(set(read_versions().values()), {99})
        # Read again from the saved PDF: the same facts.
        self.assertEqual(self._contract(LIABILITY).covers, [BUSINESS_LIABILITY])

    def test_the_download_holds_the_records_and_going_back_refuses_them(self) -> None:
        self._put("versicherungsschein.pdf", contracts_of.policy())

        archive = zipfile.ZipFile(io.BytesIO(export_account()))
        rows = json.loads(archive.read("business-Beispiel Fahrradwerkstatt/database/contract_records.json"))
        self.assertEqual([row["document_kind"] for row in rows], [ORIGINAL])
        self.assertIn("Mietsachschäden an gemieteten Räumen", rows[0]["facts_json"])

        # The contracts came with version 7; later versions add to it (test_cash_flow.py).
        self.assertGreaterEqual(SCHEMA_VERSION, 7)
        business = workspace_database_path(ANNA, self.business.workspace_id)
        with self.assertRaises(database.Error):
            rollback_database(business, 6)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        # A Personal database holds no contracts and goes back.
        self.workspace_id = None
        self.assertEqual(list_contracts(), [])
        self.assertEqual(rollback_database(user_database_path(ANNA), 6), SCHEMA_VERSION)
        self.assertEqual(schema_version(user_database_path(ANNA)), 6)


def create_second(case: _ContractTestCase) -> str:
    from document_assistant.workspaces import create_business_workspace

    return create_business_workspace(ANNA, "Zweites Geschäft").workspace_id


def _contracts_app() -> None:
    from document_assistant.contracts_ui import render_contracts_page

    render_contracts_page()


def _dashboard_app(user_id: str, workspace_id: str) -> None:
    from document_assistant.business_dashboard_ui import render_business_dashboard
    from document_assistant.workspaces import BUSINESS, Workspace

    render_business_dashboard(Workspace(workspace_id, BUSINESS, "Beispiel Fahrradwerkstatt"), user_id)


@slow
class ContractsPageTests(_ContractTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)

    def _page(self, script=_contracts_app, **options) -> AppTest:
        app = AppTest.from_function(script, default_timeout=60, **options).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_an_empty_workspace_says_where_contracts_come_from(self) -> None:
        app = self._page()

        self.assertIn("No contracts or policies yet.", app.info[0].value)
        self.assertIn("General information, not insurance or legal advice.", app.caption[0].value)

    def test_the_page_shows_findings_with_citations_and_the_contracts_with_their_changes(self) -> None:
        self._three()
        app = self._page()

        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            metrics,
            {
                "Insurance policies": "1",
                "Other contracts": "1",
                "Findings to check": "2",
                "Insufficient information": "1",
            },
        )
        text = " | ".join(element.value for element in app.markdown)
        self.assertIn(":red[**Confirmed exclusion**]", text)
        self.assertIn(":orange[**Potential gap**]", text)
        self.assertIn(":gray[**Insufficient information**]", text)
        self.assertIn("The policy states 3.000.000,00 EUR, which is less than the contract requires.", text)
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("It is not a finding that you are underinsured", captions)
        self.assertIn("📄 nachtrag.pdf: “Mietsachschäden sind ab dem 01.07.2026 nicht mehr versichert.”", captions)
        self.assertIn(f"📄 gewerbemietvertrag.pdf: “{LEASE_CLAUSE}”", captions)
        # The contracts: what stands now, and what the notice changed.
        self.assertEqual(
            [expander.label for expander in app.expander],
            [
                "Liability insurance · Muster Versicherung AG · BHV-2026-4711",
                "Commercial rental agreement · Immobilien Muster KG · GM-2026-03",
            ],
        )
        self.assertIn("**Premium**: 540,00 EUR (per year)", text)
        self.assertIn("**Personal injury (Personenschäden)**: 3.000.000,00 EUR", text)
        self.assertIn("**Damage to rented premises (Mietsachschäden)**: excluded", text)
        self.assertIn("**Changed** · Premium: 480,00 EUR (per year) → **540,00 EUR (per year)**", text)
        self.assertIn(
            "**Now excluded** · Damage to rented premises (Mietsachschäden): 300.000,00 EUR → **excluded**", text
        )
        self.assertIn("**Rent**: 1.200,00 EUR (per month)", text)
        self.assertIn("**Insurance required**: Glass insurance (Glasversicherung) · obliges: Tenant", text)
        self.assertIn("📄 nachtrag.pdf · Change notice · applies from 01.07.2026", captions)
        self.assertIn("📄 nachtrag.pdf (01.07.2026): “Jahresbeitrag neu: 540,00 EUR”", captions)
        # The lease has no address block, so its direction is unknown and it is marked for review.
        self.assertIn("marked “Needs review”", " | ".join(warning.value for warning in app.warning))
        sources = [button for button in app.button if button.label == "Source: page 1"]
        self.assertGreaterEqual(len(sources), 30)

    def test_the_contracts_and_policies_are_listed_in_a_table_each(self) -> None:
        self._three()
        app = self._page()

        policies, others = (table.value.to_dict("records") for table in app.get("dataframe"))
        # What stands now: the premium as the change notice set it.
        self.assertEqual(
            policies,
            [
                {
                    "Insurance": "Business liability insurance (Betriebshaftpflicht)",
                    "Insurer": "Muster Versicherung AG",
                    "Policy number": "BHV-2026-4711",
                    "Start": "01.01.2026",
                    "End or expiry": "01.01.2027",
                    "Period of notice": "3 Monate",
                    "Premium": "540,00 EUR (per year)",
                    "Documents": "versicherungsschein.pdf, nachtrag.pdf",
                    "Needs review": False,
                }
            ],
        )
        self.assertEqual(
            others,
            [
                {
                    "Type": "Commercial rental agreement",
                    "Contract partner": "Immobilien Muster KG",
                    "Contract number": "GM-2026-03",
                    "Start": "01.02.2026",
                    "End or expiry": "",
                    "Period of notice": "6 Monate",
                    "Costs": "Rent: 1.200,00 EUR (per month); Service charges: 250,00 EUR (per month); "
                    "Deposit: 3.600,00 EUR (once)",
                    "Documents": "gewerbemietvertrag.pdf",
                    "Needs review": True,
                }
            ],
        )
        # Each table stands under the heading of its group.
        headings = [header.value for header in app.subheader]
        self.assertLess(headings.index("Insurance policies"), headings.index("Other contracts"))

    def test_the_dashboard_sums_up_contracts_and_findings(self) -> None:
        self._three()
        app = self._page(_dashboard_app, args=(ANNA, self.business.workspace_id))

        self.assertIn("Contracts & insurance", [header.value for header in app.subheader])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Insurance policies"], metrics["Findings to check"]), ("1", "2"))


if __name__ == "__main__":
    unittest.main()
