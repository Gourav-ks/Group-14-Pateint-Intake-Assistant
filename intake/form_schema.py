# -*- coding: utf-8 -*-
"""Member 1 module: schema of the synthetic intake form + validation bindings.

The schema is the single source of truth for:
  - which fields exist, their order, and whether they are required;
  - which validator normalises each field;
  - the clarification prompt and success criterion used by the dialogue manager;
  - the machine-readable JSON Schema published to the NLU contract (Session 4,
    "JSON Schema: The LLM<->Application Contract").

Adding a field here automatically propagates to the NLU tool schema, the state
tracker, the summary generator, and the report's use-case table. That coupling
is intentional and documented in the report's design-choices section.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import validators as v


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    required: bool
    validator: Callable[[str], Any]
    prompt: str                     # clarification question shown when missing/invalid
    hint: str = ""                  # extra help for the user
    kind: str = "string"           # JSON-Schema-ish type for the NLU contract
    description: str = ""          # documented in the tool/JSON Schema


# The five required fields implement the brief's Phase I minimum: "Collect
# visit details ... clarify missing fields, and return a summary for review."
# Two safety-critical optional fields (allergies, medications) are also asked.
FIELDS: Tuple[FieldSpec, ...] = (
    FieldSpec(
        name="patient_ref", label="Patient reference", required=True,
        validator=v.validate_patient_ref,
        prompt="What is your synthetic patient reference (e.g. PT-1042)?",
        hint="Format PT-#### . We use synthetic tokens only.",
        description="Synthetic patient token in the form PT-#### (four digits).",
    ),
    FieldSpec(
        name="age", label="Age", required=True,
        validator=v.validate_age,
        prompt="What is the patient's age in years?",
        hint="A whole number from 0 to 120.",
        kind="integer",
        description="Patient age in whole years, 0-120.",
    ),
    FieldSpec(
        name="reason", label="Reason for visit", required=True,
        validator=lambda s: v.validate_text(s, label="reason for visit", min_len=3),
        prompt="What is the main reason for today's visit?",
        hint="A short phrase, e.g. 'persistent headache'.",
        description="Free-text chief complaint / reason for the visit.",
    ),
    FieldSpec(
        name="duration", label="Symptom duration", required=True,
        validator=v.validate_duration,
        prompt="How long have you had this symptom?",
        hint="e.g. '3 days', '2 weeks', or 'since Monday'.",
        description="How long the symptom has been present, with a unit.",
    ),
    FieldSpec(
        name="severity", label="Severity", required=True,
        validator=v.validate_severity,
        prompt="On a scale of 1 to 10, how severe is it?",
        hint="1 = mild, 10 = severe.",
        kind="integer",
        description="Self-reported severity, integer 1-10.",
    ),
    FieldSpec(
        name="allergies", label="Known allergies", required=False,
        validator=lambda s: v.validate_list_field(s, label="known allergies"),
        prompt="Do you have any known allergies? (say 'none' if not)",
        hint="Comma-separated, or 'none'.",
        kind="array",
        description="List of known allergies; empty list means none reported.",
    ),
    FieldSpec(
        name="medications", label="Current medications", required=False,
        validator=lambda s: v.validate_list_field(s, label="current medications"),
        prompt="Are you currently taking any medications? (say 'none' if not)",
        hint="Comma-separated, or 'none'.",
        kind="array",
        description="List of current medications; empty list means none reported.",
    ),
)

FIELD_BY_NAME: Dict[str, FieldSpec] = {f.name: f for f in FIELDS}
REQUIRED_FIELDS: Tuple[str, ...] = tuple(f.name for f in FIELDS if f.required)
ALL_FIELD_NAMES: Tuple[str, ...] = tuple(f.name for f in FIELDS)


def blank_form() -> Dict[str, Any]:
    """A fresh, empty form. None = not provided; validated values fill in."""
    return {f.name: None for f in FIELDS}


def first_missing(form: Dict[str, Any]) -> Optional[FieldSpec]:
    """Return the first required field that is still unfilled (clarify order)."""
    for f in FIELDS:
        if f.required and form.get(f.name) is None:
            return f
    return None


def completion(form: Dict[str, Any]) -> Tuple[int, int, float]:
    """(filled_required, total_required, fraction) for the progress meter."""
    total = len(REQUIRED_FIELDS)
    filled = sum(1 for n in REQUIRED_FIELDS if form.get(n) is not None)
    return filled, total, (filled / total if total else 1.0)


def validate_field(name: str, raw: str):
    """Validate one raw utterance against the schema; returns ValidationResult."""
    spec = FIELD_BY_NAME[name]
    return spec.validator(raw)


def json_schema() -> Dict[str, Any]:
    """Publish a JSON Schema for the intake tool (Session 4, function calling).

    We do not depend on a hosted LLM, so this schema is consumed by our own
    deterministic slot extractor. Keeping it explicit documents the contract
    between the NLU layer and the application logic.
    """
    props: Dict[str, Any] = {}
    for f in FIELDS:
        if f.kind == "integer":
            props[f.name] = {"type": "integer", "description": f.description}
        elif f.kind == "array":
            props[f.name] = {"type": "array", "items": {"type": "string"},
                            "description": f.description}
        else:
            props[f.name] = {"type": "string", "description": f.description}
    return {
        "name": "record_intake_field",
        "description": "Record one field of a synthetic patient intake form.",
        "parameters": {
            "type": "object",
            "properties": props,
            "required": list(REQUIRED_FIELDS),
            "additionalProperties": False,
        },
    }
