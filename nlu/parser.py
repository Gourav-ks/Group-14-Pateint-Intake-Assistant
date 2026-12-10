# -*- coding: utf-8 -*-
"""Member 2 module: deterministic NLU - intent classification and slot extraction.

Design rationale (report, design-choices / technology decision table):
A structured, rule-based extractor is used instead of a hosted LLM because
Phase I requires a *reproducible, offline, no-credential* implementation that
faculty can re-run from the README. The extractor publishes a JSON Schema
(function-calling contract, Session 4) that it fills deterministically. All
recognised intents and slot patterns are declared here as data, so behaviour is
inspectable and version-controlled rather than hidden inside a model.

Limitations (report): fixed vocabulary, keyword-bound; a Phase II extension
could swap in an LLM-backed function-calling extractor behind the same
`parse()` interface without changing the dialogue manager.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from intake.form_schema import FIELD_BY_NAME, ALL_FIELD_NAMES


# ---------------------------------------------------------------------------
# Intents
# ---------------------------------------------------------------------------
INTENTS = (
    "provide_info",   # user supplies one or more form fields
    "correction",     # user changes a value already recorded
    "confirm",        # user accepts the review summary
    "cancel",         # user abandons the intake
    "ask_help",       # user asks what to do / what's collected so far
    "greet",          # greeting / small talk
    "unknown",        # nothing recognised -> fallback (Session 2)
)


@dataclass
class NLUResult:
    text: str
    intent: str
    slots: Dict[str, str] = field(default_factory=dict)   # field name -> raw value
    target: Optional[str] = None                          # explicit correction target
    meta: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Intent patterns
# ---------------------------------------------------------------------------
_GREET = re.compile(
    r"^\s*(hi|hello|hey|good (?:morning|afternoon|evening)|namaste|greetings)\b[!. ]*$",
    re.I)
_CONFIRM = re.compile(
    r"^\s*(yes|yeah|yep|y|ok(?:ay)?|sure|correct|that'?s (?:right|correct)|"
    r"looks (?:good|right)|confirm|submit|looks fine|all good|perfect)\b[.! ]*$",
    re.I)
_CANCEL = re.compile(
    r"^\s*(cancel|quit|exit|stop|abort|nevermind|never mind|forget it|bye)\b[.! ]*$",
    re.I)
_HELP_Q = re.compile(
    r"\b(help|what (?:do|can|should) (?:i|you)|how (?:does|do|to)|"
    r"what (?:have|info|information|fields)|status|progress|what'?s next|"
    r"why (?:do|are|is))\b", re.I)
_WHAT_COLLECTED = re.compile(r"\b(what (?:have|did).*(?:collect|record|got|ask)|"
                            r"(?:show|list).*(?:collected|recorded|so far))\b", re.I)

_CORRECTION_PATTERNS = (
    # "actually my age is 35", "sorry, that was 35", "make the age 35",
    # "change the age to 35", "no, make it 35", "I meant 35"
    re.compile(r"\b(?:no[,.]?\s+)?(?:actually|sorry|i mean|i meant|"
               r"change|correct|make|set|update|edit|scratch that|"
               r"instead of|rather than)\b.*", re.I),
)
_CORRECTION_VERBS = re.compile(
    r"^(?:no[,.]?\s+)?(?:actually[,.]?\s+|sorry[,.]?\s+)?"
    r"(?:change|correct|make|set|update|edit|i mean|i meant|instead|rather)\b",
    re.I)
_CORRECTION_WORDS = re.compile(
    r"\b(actually|scratch that|i meant|instead|correction|wrong|not \d|was \d)\b", re.I)


# ---------------------------------------------------------------------------
# Slot signalling patterns (which field a phrase is about)
# ---------------------------------------------------------------------------
_SLOT_KEYWORDS: Dict[str, re.Pattern] = {
    "patient_ref": re.compile(r"\b(pt[- ]?\d{4}|patient (?:ref|reference|id|token)|"
                              r"reference (?:number|id)|my id)\b", re.I),
    "age": re.compile(r"\b(age|years? old|yo\b|i'?m \d{1,3}|patient is \d{1,3})\b", re.I),
    "reason": re.compile(r"\b(reason|chief complaint|symptom|because|"
                         r"i (?:have|feel|am (?:feeling|experiencing))|suffering|"
                         r"problem|complaint|pain|ache|fever|cough|headache|"
                         r"rash|infection|checkup|follow.?up|for (?:my|a|the))\b", re.I),
    "duration": re.compile(r"\b(days?|weeks?|months?|years?|hours?|since|"
                           r"for (?:about|around|the past|)\s*\d|how long|"
                           r"duration|started|began|onset)\b", re.I),
    "severity": re.compile(r"\b(severity|severe|pain (?:level|score)|rate|"
                           r"scale|out of 10|/\s*10|(?<!\d)[1-9]\s*(?:to|-)\s*10|"
                           r"level\s*\d|score\s*\d)\b", re.I),
    "allergies": re.compile(r"\b(allerg(?:y|ies|ic)|penicillin|peanut|"
                            r"latex|no known allergies|nka)\b", re.I),
    "medications": re.compile(r"\b(medication|medicine|meds?|taking|prescription|"
                             r"tablet|dose|drug|ibuprofen|paracetamol|aspirin|"
                             r"metformin|on\s+\w+cin)\b", re.I),
}


def _classify_intent(text: str) -> str:
    t = text.strip()
    if _GREET.match(t):
        return "greet"
    if _CONFIRM.match(t):
        return "confirm"
    if _CANCEL.match(t):
        return "cancel"
    if _HELP_Q.search(t) or _WHAT_COLLECTED.search(t):
        return "ask_help"
    if _CORRECTION_VERBS.match(t) or _CORRECTION_WORDS.search(t):
        return "correction"
    return "provide_info"


def _mentioned_fields(text: str) -> List[str]:
    """Fields explicitly named in the utterance, in schema order."""
    return [n for n in ALL_FIELD_NAMES if _SLOT_KEYWORDS[n].search(text)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse(text: str) -> NLUResult:
    """Parse one user turn into (intent, slot raw-value pairs).

    `slots` maps a field name to the *raw substring* that should be fed to
    that field's validator. The dialogue manager decides how to apply them.
    """
    text = str(text).strip()
    intent = _classify_intent(text)
    slots: Dict[str, str] = {}
    target: Optional[str] = None
    meta: Dict[str, str] = {}

    if intent in ("greet", "confirm", "cancel", "ask_help", "unknown"):
        return NLUResult(text, intent, slots, target, meta)

    mentioned = _mentioned_fields(text)

    if intent == "correction":
        # Try to resolve the single target field: explicit keyword, else the
        # last-clarified field (filled in by the dialogue manager via
        # `parse_with_context`).
        if len(mentioned) == 1:
            target = mentioned[0]
        elif mentioned:
            target = mentioned[0]
        # Strip correction framing and named field tokens to get the raw value.
        value = _strip_correction(text, target)
        if target is not None:
            slots[target] = value
        return NLUResult(text, intent, slots, target, {"raw_value": value})

    # ---- provide_info: split a potentially multi-field utterance ----------
    # e.g. "I'm 34, had a headache for 3 days, severity 6, no allergies"
    if len(mentioned) >= 2:
        for n in mentioned:
            chunk = _extract_chunk(text, n, mentioned)
            if not chunk:
                continue
            # A shared clause such as "sore throat for 2 days" must still yield
            # a clean reason and a clean duration for their own validators.
            if n == "reason":
                chunk = _remove_field_label(chunk, "reason")
            elif n == "duration":
                chunk = _remove_field_label(chunk, "duration")
            if chunk:
                slots[n] = chunk
    elif len(mentioned) == 1:
        n = mentioned[0]
        chunk = _extract_chunk(text, n, mentioned)
        if chunk:
            slots[n] = chunk
    else:
        # No keyword: treat the whole turn as the answer to the field the
        # assistant just asked about. The dialogue manager supplies that via
        # `parse_with_context`; here we leave an untargeted raw value.
        slots["__unknown__"] = _strip_leading_field(text, None)

    return NLUResult(text, intent, slots, target, meta)


def parse_with_context(text: str, pending_field: Optional[str],
                       last_filled: Optional[str] = None) -> NLUResult:
    """Context-aware parse (Session 3/5): resolves bare answers and corrections.

    `pending_field` is the field the assistant just asked for. For a correction
    that does not name a field, we first try type-based inference on the value
    (e.g. '35' -> age, 'PT-1042' -> patient_ref) before falling back to context.
    """
    res = parse(text)
    if res.intent == "correction":
        if res.target is None:
            raw_value = res.meta.get("raw_value", text)
            inferred = infer_field(raw_value)
            res.target = inferred or pending_field or last_filled
            if res.target:
                res.slots[res.target] = raw_value
                res.slots.pop("__unknown__", None)
            else:
                res.meta["unresolved_target"] = "1"
        return res
    if res.intent == "provide_info":
        # Bare answers such as "34", "3 days", "PT-1042", "none"
        bare = res.slots.pop("__unknown__", None)
        if bare is not None:
            if pending_field:
                res.slots[pending_field] = bare
            else:
                # No pending question: try type-based inference so a user who
                # volunteers unsolicited data is still understood.
                inferred = infer_field(bare)
                if inferred:
                    res.slots[inferred] = bare
                else:
                    res.intent = "unknown"
                    res.slots["__unknown__"] = bare
    return res


def _strip_leading_field(text: str, field: Optional[str]) -> str:
    """Remove leading 'it is / my X is / the X is / for' scaffolding."""
    t = text.strip()
    t = re.sub(r"^(?:it'?s|it is|that'?s|that is|the value is|value is)\s+", "", t,
               flags=re.I)
    t = re.sub(r"^(?:my|the|patient'?s?)\s+[\w ]{0,24}?\s*(?:is|was|:|=)\s+", "", t,
               flags=re.I)
    t = re.sub(r"^(?:i (?:am|have|feel|am feeling)|it'?s about)\s+", "", t,
               flags=re.I)
    return t.strip(" .,") or text.strip()


def _strip_correction(text: str, target: Optional[str]) -> str:
    t = text.strip()
    t = re.sub(r"^(?:no|nope)[,.]?\s+", "", t, flags=re.I)
    t = re.sub(r"^(?:actually|sorry|correction|scratch that)[,.:]?\s+", "", t,
               flags=re.I)
    t = re.sub(r"^(?:change|correct|make|set|update|edit|i mean|i meant|"
               r"instead of|rather than)\b", "", t, flags=re.I)
    if target:
        # remove "the <field> to|is|=" and common labels
        t = re.sub(r"\b(?:the\s+)?%s\s*(?:to|is|=|as|from)\s+" %
                   re.escape(target.replace("_", " ")), "", t, flags=re.I)
    t = re.sub(r"^(?:to|is|was|as|from|it|that)\s+", "", t, flags=re.I)
    return _strip_leading_field(t, target)


_SEPARATORS = re.compile(r"\s*(?:,|;|\band\b|\balso\b|\bplus\b|\bthen\b|\band my\b)\s*",
                         re.I)


def _extract_chunk(text: str, field: str, all_mentioned: List[str]) -> str:
    """Pull the substring relevant to `field` from a multi-field utterance."""
    # Build a splitter that also breaks before other fields' keywords.
    pieces = _SEPARATORS.split(text)
    if len(pieces) > 1:
        # Score each piece for this field vs the others.
        scored = []
        for p in pieces:
            p = p.strip()
            if not p:
                continue
            mine = bool(_SLOT_KEYWORDS[field].search(p))
            others = sum(1 for o in all_mentioned
                         if o != field and _SLOT_KEYWORDS[o].search(p))
            scored.append((p, (2 if mine else 0) - others))
        if scored and any(s[1] > 0 for s in scored):
            best = max(scored, key=lambda s: s[1])
            if best[1] > 0:
                return _strip_leading_field(best[0], field)
    # Single-field utterance: strip field label and return the value.
    return _strip_leading_field(_remove_field_label(text, field), field)


def _remove_field_label(text: str, field: str) -> str:
    """Strip field-label scaffolding from a single-field phrase.

    For `duration` we *search* for a duration phrase anywhere in the chunk,
    because a shared chunk often contains the reason too ("sore throat for 2
    days"). This is more reliable than deleting a leading preposition.
    """
    s = text.strip()

    if field == "duration":
        # Prefer an explicit "<n> <unit>" or "since <day>" phrase.
        m = re.search(r"\b\d{1,3}\s*(?:hours?|hrs?|days?|d|weeks?|wks?|w|"
                      r"months?|mos?|years?|yrs?|y)\b", s, re.I)
        if m:
            return m.group(0)
        m = re.search(r"\b(?:since\s+)?(?:yesterday|today|"
                      r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                      r"last\s+\w+)\b", s, re.I)
        if m:
            return ("since " + m.group(0)) if not m.group(0).lower().startswith("since") \
                else m.group(0)
        # fall through to generic label stripping
        return re.sub(r"\s+", " ",
                      re.sub(r"\b(?:for|duration|how long|started|began|onset)\s*"
                             r"(?:about|around|the past)?\s*", " ", s,
                             flags=re.I)).strip(" .,") or s

    if field == "reason":
        # Strip leading "here for a / for a / i have / i feel / it's ...".
        t = re.sub(r"^\s*(?:here\s+)?(?:i'?m\s+here\s+)?(?:for\s+)?"
                   r"(?:a|an|the)\s+", "", s, flags=re.I)
        t = re.sub(r"^\s*(?:reason|chief complaint|because|i (?:have|feel|"
                   r"am feeling|am experiencing)|suffering from|the problem is)"
                   r"\s*(?:is|:|=|of)?\s*", " ", t, flags=re.I)
        # Strip a trailing "for <duration>" / "since ...".
        t = re.sub(r"\s+(?:for|since)\s+(?:about\s+|around\s+|the past\s+)?"
                   r"(?:\d+\s*\w+|yesterday|today|monday|tuesday|wednesday|"
                   r"thursday|friday|saturday|sunday|last\s+\w+)\s*$",
                   "", t, flags=re.I)
        t = re.sub(r"\s+", " ", t).strip(" .,")
        return t or s

    labels = {
        "patient_ref": r"\b(?:patient (?:ref|reference|id)|my (?:id|reference)|ref(?:erence)?)\s*(?:is|:|=|no\.?|#)?\s*",
        "age": r"\b(?:my |the |patient'?s? )?(?:age)\s*(?:is|:|=)?\s*|\bi'?m\s+|\byears?\s*old\b|\byo\b",
        "severity": r"\b(?:severity|pain (?:level|score)|rate|scale|score|level)\s*(?:is|of|:|=)?\s*|\bout of\s*|\b/\s*10\b",
        "allergies": r"\b(?:allerg(?:y|ies|ic)|known allergies)\s*(?:to|are|is|:|=)?\s*",
        "medications": r"\b(?:medication|medicine|meds?|taking|prescription|drugs?)\s*(?:are|is|:|=)?\s*",
    }
    pat = labels.get(field)
    if not pat:
        return s
    t = re.sub(pat, " ", s, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" .,")
    return t or s


def infer_field(bare: str) -> Optional[str]:
    """Guess which field a bare value belongs to by its shape.

    Public because the dialogue manager also uses it to resolve a correction
    target when the user does not name the field explicitly.
    """
    if not bare or not bare.strip():
        return None
    if bare.strip().lower() in ("none", "no", "nka", "nil", "nothing") or \
            bare.strip().startswith("no "):
        return None
    return _infer_field(bare)


def _infer_field(bare: str) -> Optional[str]:
    """Guess which field a bare value belongs to by its shape."""
    t = bare.strip()
    if re.fullmatch(r"PT-?\d{4}", t, re.I):
        return "patient_ref"
    if re.fullmatch(r"\d{1,3}\s*(?:hours?|hrs?|days?|weeks?|wks?|months?|mos?|years?|yrs?|d|w|m|y)", t, re.I) \
            or re.match(r"^since\b", t, re.I):
        return "duration"
    if t.lower() in ("none", "no", "nka", "nil", "nothing"):
        return "allergies"
    if re.fullmatch(r"\d{1,3}", t):
        n = int(t)
        return "severity" if n <= 10 else "age"
    return None


def tool_contract() -> dict:
    """Return the published JSON Schema (Session 4 function-calling contract)."""
    from intake.form_schema import json_schema
    return json_schema()
