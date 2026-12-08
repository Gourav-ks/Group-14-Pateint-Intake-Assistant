# -*- coding: utf-8 -*-
"""Deterministic scenario definitions (Member 4, shared evidence).

These drive:
  - D1 use-case table (5 distinct conversational scenarios),
  - D3 five working transcripts,
  - D4 functional + negative/edge tests,
  - the video script's live demonstrations.

Each scenario is a list of user turns played against a fresh session. `expect`
is a machine-checkable success criterion so the test suite and the report
"expected vs actual" table stay in sync (D4).
"""
from __future__ import annotations

from typing import Any, Dict, List

from app.service import IntakeService
from generation.responder import BANNER


SCENARIOS: Dict[str, Dict[str, Any]] = {
    "basic": {
        "description": "UC1 - Full intake, one field at a time, context carried across turns.",
        "turns": [
            "PT-1042",
            "34",
            "persistent headache",
            "3 days",
            "6",
            "penicillin",
            "ibuprofen",
            "yes",
        ],
        "expect": {
            "phase": "done",
            "fields": {"patient_ref": "PT-1042", "age": 34,
                       "reason": "persistent headache", "duration": "3 days",
                       "severity": 6, "allergies": ["penicillin"],
                       "medications": ["ibuprofen"]},
            "has_summary": True,
        },
    },
    "multi_field": {
        "description": "UC2 - Several fields supplied in one utterance (multi-slot extraction).",
        "turns": [
            "PT-2087, I'm 29, here for a sore throat for 2 days",
            "4",
            "none",
            "paracetamol",
            "yes",
        ],
        "expect": {
            "phase": "done",
            "fields": {"patient_ref": "PT-2087", "age": 29,
                       "reason": "sore throat", "duration": "2 days",
                       "severity": 4, "allergies": [], "medications": ["paracetamol"]},
            "has_summary": True,
        },
    },
    "invalid": {
        "description": "UC3 - Invalid inputs are rejected with hints, then corrected.",
        "turns": [
            "PT-1042",
            "34",
            "headache",
            "since Monday",
            "twelve",           # invalid severity (out of 1-10)
            "9",                # valid retry
            "none",
            "none",
            "yes",
        ],
        "expect": {
            "phase": "done",
            "fields": {"severity": 9},
            "rejected_count": 1,
            "has_summary": True,
        },
    },
    "correction": {
        "description": "UC4 - User applies a correction; summary is regenerated.",
        "turns": [
            "PT-3310",
            "45",
            "lower back pain",
            "2 weeks",
            "5",
            "none",
            "none",
            "actually my age is 46",   # correction during review
            "yes",
        ],
        "expect": {
            "phase": "done",
            "fields": {"age": 46},
            "corrections": 1,
            "has_summary": True,
        },
    },
    "review_high": {
        "description": "UC5 - Review + high-severity triage flag + cited guide notes.",
        "turns": [
            "PT-9001",
            "58",
            "chest pain",
            "1 hour",
            "9",
            "none",
            "aspirin",
            "yes",
        ],
        "expect": {
            "phase": "done",
            "fields": {"severity": 9},
            "triage": True,
            "has_citations": True,
            "has_summary": True,
        },
    },
}


# ---- negative / edge scenarios (D4: at least two) ---------------------------
NEGATIVE_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "neg_pii": {
        "description": "NEG1 - Real-looking PII (email / name) is refused.",
        "turns": [
            "my name is Rahul and my email is rahul@example.com",
        ],
        "expect": {
            "pii_rejected": True,
            "no_value_stored": True,
        },
    },
    "neg_unknown_cancel": {
        "description": "NEG2 - Unparseable input then cancellation; graceful fallback, no crash.",
        "turns": [
            "asdf qwerty zxcv",
            "cancel",
        ],
        "expect": {
            "cancelled": True,
            "no_exception": True,
        },
    },
}


def run_scenario(name: str) -> Dict[str, Any]:
    """Play one scenario and return a transcript + collected evidence."""
    sc = SCENARIOS.get(name) or NEGATIVE_SCENARIOS.get(name)
    if not sc:
        raise KeyError(name)
    svc = IntakeService()
    sid = svc.new_session()
    g = svc.greeting(sid)
    transcript_lines: List[str] = [
        "Patient Intake Assistant - scenario '%s'" % name,
        "=" * 62,
        "ASSISTANT: " + g.reply.strip(),
    ]
    rejected_total = 0
    summaries: List[Dict[str, Any]] = []
    last: Any = None
    pii_seen = False
    for t in sc["turns"]:
        transcript_lines.append("\nUSER: " + t)
        try:
            resp = svc.turn(sid, t)
        except Exception as e:  # defensive: evidence that no crash occurs
            transcript_lines.append("\nASSISTANT: [EXCEPTION] %r" % e)
            return {
                "name": name, "transcript": "\n".join(transcript_lines),
                "error": repr(e), "no_exception": False,
            }
        last = resp
        rejected_total += len(resp.rejected)
        transcript_lines.append("ASSISTANT [%s]: %s" % (resp.progress, resp.reply.strip()))
        if resp.summary:
            summaries.append(resp.summary)
        if "pii" in resp.reply.lower() or "identifier" in resp.reply.lower():
            # not a reliable signal; we compute from events instead below
            pass
    st = svc.snapshot(sid)
    pii_seen = any("pii" in str(e.get("detail", "")).lower() or
                   "personal" in str(e.get("detail", "")).lower() or
                   "identifier" in str(e.get("detail", "")).lower()
                   for e in st["events"])
    out: Dict[str, Any] = {
        "name": name,
        "description": sc["description"],
        "transcript": "\n".join(transcript_lines),
        "final_phase": st["phase"],
        "final_form": st["form"],
        "rejected_total": rejected_total,
        "corrections": st["corrections"],
        "summaries_shown": len(summaries),
        "has_summary": len(summaries) > 0,
        "last_reply": last.reply if last else "",
        "events": st["events"],
    }
    if summaries:
        out["summary"] = summaries[-1]
        out["has_citations"] = bool(summaries[-1].get("citations"))
        out["triage"] = bool(summaries[-1].get("triage"))
    else:
        out["has_citations"] = False
        out["triage"] = False
    out["pii_rejected"] = pii_seen
    return out


def run_all() -> Dict[str, Dict[str, Any]]:
    return {n: run_scenario(n) for n in
            list(SCENARIOS) + list(NEGATIVE_SCENARIOS)}


if __name__ == "__main__":
    import json
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "transcript"}
                      for k, v in run_all().items()}, indent=2, default=str))
