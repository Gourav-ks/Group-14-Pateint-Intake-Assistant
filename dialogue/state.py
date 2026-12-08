# -*- coding: utf-8 -*-
"""Member 3 module: dialogue state, memory and turn policy.

This is the "dialogue manager" from the course architecture (Session 3) with
short-term working memory (Session 5). It implements the rubric behaviours:

  * carries *context across turns* (the form persists in ConversationState);
  * *asks for missing information* (driven by form_schema.first_missing/first
    unfilled field, one clarification at a time);
  * handles *missing/invalid information* (validator errors -> bounded re-ask
    with a hint, never silently accepting bad data);
  * *applies a user correction* (overwrites a recorded value and re-renders the
    review summary);
  * graceful fallbacks for unknown input, cancellation, help, and empty input.

Memory model (Session 5 mapping, documented in the report):
  - working memory  : `history` - recent turns kept for context;
  - episodic memory : `events` - append-only audit of what happened;
  - semantic memory : the `form` itself - structured facts about this visit.

The class is framework-agnostic (no Flask/CLI imports) so the CLI, the web UI,
and the callable API are thin adapters over the exact same `handle()` method.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from intake.form_schema import (
    FIELDS, FIELD_BY_NAME, blank_form, completion, validate_field,
)
from nlu.parser import parse_with_context
from generation.responder import render_summary, render_welcome, progress_line

MAX_RETRIES = 3   # after this, escalate the hint instead of looping silently

_session_ids = itertools.count(1)


@dataclass
class Response:
    """What one turn returns to any adapter (CLI / API / web)."""
    reply: str
    session_id: int
    phase: str
    pending_field: Optional[str]
    progress: str
    form: Dict[str, Any] = field(default_factory=dict)
    filled: int = 0
    total: int = 0
    summary: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    accepted: List[str] = field(default_factory=list)
    rejected: List[str] = field(default_factory=list)


@dataclass
class ConversationState:
    session_id: int = 0
    phase: str = "collecting"        # collecting | review | done | cancelled
    form: Dict[str, Any] = field(default_factory=blank_form)
    pending_field: Optional[str] = None
    last_filled: Optional[str] = None
    retry_counts: Dict[str, int] = field(default_factory=dict)
    history: List[Dict[str, str]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    corrections: int = 0
    review_shown: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id, "phase": self.phase,
            "form": dict(self.form), "pending_field": self.pending_field,
            "last_filled": self.last_filled,
            "retry_counts": dict(self.retry_counts),
            "history": list(self.history), "events": list(self.events),
            "turn": self.turn, "corrections": self.corrections,
            "review_shown": self.review_shown,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConversationState":
        s = cls()
        for k, v in d.items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


class DialogueManager:
    """Stateless policy object; all state lives in a ConversationState."""

    def new_session(self) -> ConversationState:
        st = ConversationState(session_id=next(_session_ids))
        st.pending_field = self._next_pending(st.form)
        st.events.append({"turn": 0, "type": "session_start",
                          "detail": "New intake session created."})
        return st

    # -- helpers ----------------------------------------------------------
    def _next_pending(self, form: Dict[str, Any]) -> Optional[str]:
        """First field (required or optional) that is still unfilled."""
        for f in FIELDS:
            if form.get(f.name) is None:
                return f.name
        return None

    def _log(self, st: ConversationState, type_: str, detail: str) -> Dict[str, Any]:
        e = {"turn": st.turn, "type": type_, "detail": detail}
        st.events.append(e)
        return e

    def _progress(self, form: Dict[str, Any]) -> str:
        # The brief asks us to clarify missing fields; we ask all FIELDS, not
        # just the required ones. Progress therefore counts every field.
        total = len(FIELDS)
        filled = sum(1 for f in FIELDS if form.get(f.name) is not None)
        return "%d/%d" % (filled, total)

    # -- opening message --------------------------------------------------
    def greeting(self, st: ConversationState) -> Response:
        return Response(
            reply=render_welcome() + "\n\n" + self._ask(st),
            session_id=st.session_id, phase=st.phase,
            pending_field=st.pending_field,
            progress=self._progress(st.form), form=dict(st.form),
            **self._counts(st.form),
        )

    def _ask(self, st: ConversationState) -> str:
        """Compose the next clarification question (with hint after a retry)."""
        name = st.pending_field
        if name is None:
            return ""
        spec = FIELD_BY_NAME[name]
        prefix = ""
        retries = st.retry_counts.get(name, 0)
        if retries == 1:
            prefix = "Let's try that again. "
        elif retries >= 2:
            prefix = "Still with this field. "
        q = prefix + spec.prompt
        if spec.hint:
            q += "  (" + spec.hint + ")"
        return q

    def _counts(self, form: Dict[str, Any]) -> Dict[str, int]:
        f, t, _ = completion(form)
        return {"filled": f, "total": t}

    # -- main turn handler ------------------------------------------------
    def handle(self, st: ConversationState, text: str) -> Response:
        text = (text or "").strip()
        st.turn += 1
        st.history.append({"speaker": "user", "text": text})
        accepted: List[str] = []
        rejected: List[str] = []
        added_events: List[Dict[str, Any]] = []

        if not text:
            self._log(st, "empty_input", "User sent an empty turn.")
            reply = "I didn't catch that. " + self._ask(st)
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        parsed = parse_with_context(text, st.pending_field, st.last_filled)
        self._log(st, "nlu", "intent=%s slots=%s target=%s" %
                 (parsed.intent, sorted(k for k in parsed.slots if k != "__unknown__"),
                  parsed.target))

        # ----- route by intent ------------------------------------------
        if parsed.intent == "cancel":
            st.phase = "cancelled"
            self._log(st, "cancel", "User cancelled the intake.")
            reply = ("Intake cancelled. No information has been submitted. "
                     "Type 'start' to begin a fresh intake.")
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        if parsed.intent == "ask_help":
            reply = self._help(st)
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        if parsed.intent == "greet":
            reply = "Hello! " + self._ask(st)
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        if parsed.intent == "confirm":
            if st.phase == "review":
                st.phase = "done"
                self._log(st, "submit", "User confirmed; summary finalised for review.")
                reply = ("Thank you. Your intake summary is complete and has been "
                         "finalised for clinician review. (Demo mode: it is printed "
                         "above and saved to this session; nothing is sent anywhere.)")
            elif st.phase == "done":
                reply = "This intake is already finalised. Type 'start' for a new one."
            else:
                self._log(st, "premature_confirm",
                          "Confirm received before all fields were collected.")
                reply = ("We're not ready to confirm yet - a few details are still "
                         "missing. " + self._ask(st))
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        # ----- apply slots (provide_info or correction) ------------------
        is_correction = parsed.intent == "correction"
        slot_items = [(k, v) for k, v in parsed.slots.items() if k != "__unknown__"]
        if "__unknown__" in parsed.slots and st.pending_field:
            slot_items.append((st.pending_field, parsed.slots["__unknown__"]))

        errors: List[str] = []
        for name, raw in slot_items:
            name = self._resolve_target(name, parsed, st, is_correction)
            if name is None or name not in FIELD_BY_NAME:
                continue
            res = validate_field(name, raw)
            if res.ok:
                prev = st.form.get(name)
                st.form[name] = res.value
                st.last_filled = name
                st.retry_counts[name] = 0
                accepted.append(name)
                if is_correction and prev is not None:
                    st.corrections += 1
                    self._log(st, "correction",
                              "Corrected %s: %r -> %r" % (name, prev, res.value))
                else:
                    self._log(st, "field_set", "Set %s = %r" % (name, res.value))
            else:
                rejected.append(name)
                st.retry_counts[name] = st.retry_counts.get(name, 0) + 1
                errors.append(self._format_error(name, raw, res, st))
                self._log(st, "validation_error",
                          "%s rejected: %s" % (name, res.error or "invalid"))

        # after a correction made during review, always re-show the summary
        re_review = (st.phase == "review" and is_correction and accepted)

        # ----- decide next state ----------------------------------------
        pending = self._next_pending(st.form)
        st.pending_field = pending

        if errors:
            reply = " ".join(errors) + " " + self._ask(st)
            # A validation error keeps us in collecting mode.
            if st.phase == "review":
                st.phase = "collecting"
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events)

        if pending is None:
            # everything filled
            if re_review or st.phase in ("collecting", "review") and not st.review_shown:
                pass
            summary = render_summary(st.form, st)
            st.phase = "review"
            if not st.review_shown:
                st.review_shown = True
            st.pending_field = None
            reply = ("Great, I have everything I need. Please review your intake "
                     "summary:\n\n" + summary["text"] +
                     "\n\nIs this correct? (yes / no, or tell me what to change - "
                     "e.g. 'actually my age is 35')")
            self._log(st, "review", "Summary shown for user review (correction=%s)." %
                      bool(re_review))
            st.history.append({"speaker": "assistant", "text": reply})
            return self._pack(st, reply, accepted, rejected, added_events,
                             summary=summary)

        # still collecting
        if st.phase == "review":
            st.phase = "collecting"   # a change introduced a new gap
        reply = self._ask(st)
        if accepted:
            reply = self._ack(accepted) + " " + reply
        st.history.append({"speaker": "assistant", "text": reply})
        return self._pack(st, reply, accepted, rejected, added_events)

    # -- helper methods --------------------------------------------------
    def _resolve_target(self, name: str, parsed, st: ConversationState,
                         is_correction: bool) -> Optional[str]:
        if is_correction:
            return parsed.target or st.pending_field or st.last_filled
        return name

    def _format_error(self, name, raw, res, st) -> str:
        label = FIELD_BY_NAME[name].label
        base = "I couldn't record the %s. %s" % (label, res.error or "That value is invalid.")
        if res.hint:
            base += " " + res.hint
        if st.retry_counts.get(name, 0) >= MAX_RETRIES:
            base += (" We've tried a few times - if you're unsure, type 'help' "
                     "to see the format, or 'cancel' to stop.")
        return base

    def _ack(self, accepted: List[str]) -> str:
        labels = [FIELD_BY_NAME[a].label for a in accepted]
        if len(labels) == 1:
            return "Got it - %s recorded." % labels[0]
        return "Got it - %s recorded." % ", ".join(labels[:-1]) + " and " + labels[-1]

    def _help(self, st: ConversationState) -> str:
        lines = ["Here's where we are: " + progress_line(st.form)]
        filled = [FIELD_BY_NAME[f.name].label + "=" + repr(st.form[f.name])
                  for f in FIELDS if st.form.get(f.name) is not None]
        if filled:
            lines.append("Collected so far: " + "; ".join(filled) + ".")
        missing = [FIELD_BY_NAME[f.name].label for f in FIELDS
                   if st.form.get(f.name) is None]
        if missing:
            lines.append("Still needed: " + ", ".join(missing) + ".")
        lines.append("Just answer the question in your own words; say 'none' for "
                     "list fields. You can fix any value by saying "
                     "'actually my age is 35'. Type 'cancel' to stop.")
        if st.pending_field:
            lines.append("")
            lines.append(self._ask(st))
        return "\n".join(lines)

    def _pack(self, st, reply, accepted, rejected, added_events,
              summary=None) -> Response:
        # include only events from this turn for the response payload
        turn_events = [e for e in st.events if e.get("turn") == st.turn]
        f = sum(1 for fld in FIELDS if st.form.get(fld.name) is not None)
        t = len(FIELDS)
        return Response(
            reply=reply, session_id=st.session_id, phase=st.phase,
            pending_field=st.pending_field, progress=self._progress(st.form),
            form=dict(st.form), filled=f, total=t, summary=summary,
            events=turn_events, accepted=accepted, rejected=rejected,
        )
