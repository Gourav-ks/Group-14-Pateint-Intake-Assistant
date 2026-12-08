# -*- coding: utf-8 -*-
"""Member 4 module: response generation (NLG) and the review summary.

The report's design-choices section explains the trade-off: we use template
NLG rather than free-form LLM generation because (a) it is deterministic and
reproducible (no temperature / sampling), (b) a mis-stated clinical value is a
safety issue, and (c) it keeps Phase I runnable with zero external services.
The `render_*` functions are the only place user-visible text is composed, so
the language layer is independent of the dialogue policy and easy to extend
with an LLM-backed paraphraser in Phase II.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from intake.form_schema import FIELDS, FIELD_BY_NAME, completion


BANNER = "=" * 62
THIN = "-" * 62


def render_welcome() -> str:
    return (
        "Welcome to the CLINIC PATIENT INTAKE ASSISTANT (synthetic demo).\n"
        + THIN + "\n"
        "I'll collect a few details about your visit, check anything that's "
        "missing or looks wrong, and then show you a summary to review.\n"
        "Use only synthetic data (e.g. PT-1042). Type 'help' anytime, or "
        "'cancel' to stop.\n" + BANNER
    )


def format_citation(doc_id: str, title: str) -> str:
    return "[%s] %s" % (doc_id, title)


def progress_line(form: Dict[str, Any]) -> str:
    f, t, frac = completion(form)
    bar_len = 20
    filled_len = int(round(frac * bar_len))
    bar = "#" * filled_len + "-" * (bar_len - filled_len)
    return "Progress: [%s] %d/%d required fields" % (bar, f, t)


def _fmt_value(name: str, value: Any) -> str:
    if value is None:
        return "not provided"
    if isinstance(value, list):
        return ", ".join(value) if value else "none reported"
    if name == "severity":
        return "%s / 10" % value
    if name == "age":
        return "%s years" % value
    if name == "patient_ref":
        return str(value)
    return str(value)


def render_summary(form: Dict[str, Any], state: Any = None) -> Dict[str, Any]:
    """Build the 'outcome the user can act on' - a reviewable intake summary.

    Returns a dict with both a human-readable `text` block and a structured
    `fields` dict, so the same artifact feeds the CLI, the web UI, and the
    machine-readable API response. Retrieval citations and a triage note are
    attached (Session 6 retrieval; D1 measurable objective).
    """
    from retrieval.guide import retrieve

    lines: List[str] = []
    lines.append(BANNER)
    lines.append("PATIENT INTAKE SUMMARY  (synthetic - for clinician review)")
    lines.append(THIN)
    fields: Dict[str, Any] = {}
    for f in FIELDS:
        val = form.get(f.name)
        fields[f.name] = val
        lines.append("  %-22s : %s" % (f.label, _fmt_value(f.name, val)))
    lines.append(THIN)
    lines.append(progress_line(form))

    # --- triage flag (a concrete, measurable objective from the brief) ----
    severity = form.get("severity")
    triage = None
    if isinstance(severity, int) and severity >= 8:
        triage = "PRIORITY - high self-reported severity (>=8). Recommend urgent triage review."
    if triage:
        lines.append("  NOTE: " + triage)

    # --- retrieval: cite the most relevant guide entries (Session 6) ------
    reason = str(form.get("reason") or "")
    query_parts = [reason, str(form.get("duration") or ""),
                  str(form.get("severity") or ""),
                  "allergies medications" if form.get("allergies") is not None else ""]
    if triage:
        query_parts.append("severe urgent triage")
    query = " ".join(p for p in query_parts if p).strip() or "intake preparation"
    hits = retrieve(query, top_k=2)
    citations: List[str] = []
    if hits:
        lines.append(THIN)
        lines.append("  Relevant clinic-guide notes (synthetic, cited):")
        for h in hits:
            lines.append("   - " + h.citation + " -> " + h.snippet[:120].rstrip() +
                         ("..." if len(h.snippet) > 120 else ""))
            citations.append(h.citation)
    lines.append(BANNER)

    text = "\n".join(lines)
    return {
        "text": text,
        "fields": fields,
        "triage": triage,
        "citations": citations,
        "status": "ready_for_review",
        "corrections_applied": (state.corrections if state is not None else 0),
    }
