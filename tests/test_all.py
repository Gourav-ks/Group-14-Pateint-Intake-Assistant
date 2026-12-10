# -*- coding: utf-8 -*-
"""Phase I test suite (D4): functional + negative/edge tests.

Run:  python -m pytest -v
      (or: python -m tests.run_tests   for a dependency-free runner)

Evidence for the report is produced by `tests/make_evidence.py`, which executes
the exact same scenarios and writes transcripts + a machine-checkable
expected/actual table to docs/.
"""
from __future__ import annotations

import pytest

from intake import validators as v
from intake.form_schema import blank_form, first_missing, validate_field, json_schema
from nlu.parser import parse, parse_with_context, infer_field, tool_contract
from retrieval.guide import retrieve, GUIDE
from dialogue.state import DialogueManager
from app.service import IntakeService
from tests.scenarios import SCENARIOS, NEGATIVE_SCENARIOS, run_scenario


# ===========================================================================
# Unit tests: validators (Member 1)
# ===========================================================================
class TestValidators:
    def test_patient_ref_ok(self):
        assert v.validate_patient_ref("PT-1042").value == "PT-1042"

    def test_patient_ref_rejects_pii(self):
        r = v.validate_patient_ref("john@example.com")
        assert r.ok is False and "email" in r.error

    def test_age_range(self):
        assert v.validate_age("34").value == 34
        assert v.validate_age("seven").value == 7
        assert v.validate_age("150").ok is False

    def test_severity_scale(self):
        assert v.validate_severity("6").value == 6
        assert v.validate_severity("12").ok is False

    def test_duration_normalisation(self):
        assert v.validate_duration("3 days").value == "3 days"
        assert v.validate_duration("2 wks").value == "2 weeks"
        assert v.validate_duration("since Monday").value == "since monday"

    def test_list_none_vs_required(self):
        assert v.validate_list_field("none", "allergies").value == []
        assert v.validate_list_field("", "allergies").ok is False


# ===========================================================================
# Unit tests: NLU (Member 2)
# ===========================================================================
class TestNLU:
    def test_intents(self):
        assert parse("hello").intent == "greet"
        assert parse("yes").intent == "confirm"
        assert parse("cancel").intent == "cancel"
        assert parse("help").intent == "ask_help"

    def test_correction_detected(self):
        r = parse_with_context("actually my age is 35", pending_field="age")
        assert r.intent == "correction"
        assert r.target == "age"

    def test_bare_value_context(self):
        r = parse_with_context("PT-1042", pending_field="patient_ref")
        assert r.slots.get("patient_ref") == "PT-1042"

    def test_infer_field_shapes(self):
        assert infer_field("PT-1234") == "patient_ref"
        assert infer_field("3 days") == "duration"
        assert infer_field("34") == "age"
        assert infer_field("7") == "severity"

    def test_json_schema_contract(self):
        s = tool_contract()
        assert s["name"] == "record_intake_field"
        assert "patient_ref" in s["parameters"]["properties"]
        assert "reason" in s["parameters"]["required"]

    def test_multi_field_shared_clause(self):
        r = parse("PT-2087, I'm 29, here for a sore throat for 2 days")
        assert r.intent == "provide_info"
        assert r.slots == {
            "patient_ref": "PT-2087",
            "age": "29",
            "reason": "sore throat",
            "duration": "2 days",
        }

    def test_multi_field_label_stripping_safety_fields(self):
        r = parse("severity 6, no allergies, taking ibuprofen")
        assert r.intent == "provide_info"
        assert r.slots == {
            "severity": "6",
            "allergies": "no",
            "medications": "ibuprofen",
        }

    def test_age_years_old_and_duration_abbreviations(self):
        r = parse("I'm 34 years old")
        assert r.slots.get("age") == "34"
        assert infer_field("2 wks") == "duration"
        assert infer_field("3 hrs") == "duration"

    def test_infer_severity_fraction_and_symptom_keywords(self):
        assert infer_field("8/10") == "severity"
        assert infer_field("7 out of 10") == "severity"
        r = parse("PT-1042, dizziness for 3 days")
        assert r.slots.get("patient_ref") == "PT-1042"
        assert r.slots.get("reason") == "dizziness"
        assert r.slots.get("duration") == "3 days"


# ===========================================================================
# Unit tests: retrieval (Member 4)
# ===========================================================================
class TestRetrieval:
    def test_retrieve_returns_citable_hits(self):
        hits = retrieve("allergy medications safety", top_k=2)
        assert 0 < len(hits) <= 2
        assert all(h.doc_id.startswith("G") for h in hits)
        assert any(h.doc_id == "G3" for h in hits)

    def test_triage_doc_ranked_for_severe(self):
        hits = retrieve("severe 9 chest pain urgent triage", top_k=2)
        assert any(h.doc_id == "G4" for h in hits)


# ===========================================================================
# Unit tests: dialogue state / memory (Member 3)
# ===========================================================================
class TestDialogue:
    def test_context_carried_across_turns(self):
        svc = IntakeService(); sid = svc.new_session()
        svc.turn(sid, "PT-1042")
        r = svc.turn(sid, "34")
        st = svc.snapshot(sid)
        assert st["form"]["patient_ref"] == "PT-1042"   # earlier turn persists
        assert st["form"]["age"] == 34

    def test_asks_for_missing_field(self):
        svc = IntakeService(); sid = svc.new_session()
        r = svc.turn(sid, "PT-1042")
        assert r.pending_field == "age"        # clarifies next missing field
        assert "age" in r.reply.lower()

    def test_invalid_input_bounded_reask(self):
        svc = IntakeService(); sid = svc.new_session()
        for _ in range(3):
            r = svc.turn(sid, "not a ref!!")
        assert "PT-" in r.reply                       # escalating hint present
        assert svc.snapshot(sid)["form"]["patient_ref"] is None

    def test_correction_overwrites(self):
        svc = IntakeService(); sid = svc.new_session()
        svc.turn(sid, "PT-3310"); svc.turn(sid, "45")
        r = svc.turn(sid, "actually my age is 46")
        assert svc.snapshot(sid)["form"]["age"] == 46


# ===========================================================================
# Scenario tests: 5 use cases (D3/D4)
# ===========================================================================
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_use_case(name):
    o = run_scenario(name)
    e = SCENARIOS[name]["expect"]
    assert o.get("error") is None, o.get("error")
    assert o["final_phase"] == e.get("phase", "done"), (name, o["final_phase"])
    if "fields" in e:
        for k, val in e["fields"].items():
            assert o["final_form"][k] == val, (name, k, o["final_form"][k], val)
    if "rejected_count" in e:
        assert o["rejected_total"] == e["rejected_count"]
    if "corrections" in e:
        assert o["corrections"] == e["corrections"]
    assert o["has_summary"] == e.get("has_summary", True)
    if e.get("triage"):
        assert o["triage"] is True
    if e.get("has_citations"):
        assert o["has_citations"] is True


# ===========================================================================
# Negative / edge tests (D4: at least two)
# ===========================================================================
@pytest.mark.parametrize("name", list(NEGATIVE_SCENARIOS))
def test_negative(name):
    o = run_scenario(name)
    assert o.get("error") is None           # no exception
    if name == "neg_pii":
        assert o["final_form"]["patient_ref"] is None   # PII not stored
        assert o["rejected_total"] >= 1
    if name == "neg_unknown_cancel":
        assert o["final_phase"] == "cancelled"
