# -*- coding: utf-8 -*-
"""Member 1 module: field-level validators for the synthetic intake form.

Every validator is a pure function: raw user text -> ValidationResult.
No validator performs IO, stores state, or calls an external service. This
makes the validation layer independently testable and auditable, which matters
for a clinical-intake context where a wrong normalisation is a safety issue.

See docs/architecture.png (component "Validators") and the technology decision
table in the technical report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of one field validation."""
    ok: bool
    value: Any = None
    error: Optional[str] = None
    hint: Optional[str] = None


# ---------------------------------------------------------------------------
# PII guard (assignment section 3: "avoid real credentials, PII")
# ---------------------------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s.-]?){9,14}\d(?!\d)")
_SSNISH = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_LONG_DIGITS = re.compile(r"\b\d{8,}\b")
_NAMEISH = re.compile(
    r"\b(?:my name is|i am|patient name|mr\.?|mrs\.?|ms\.?|dr\.?)\s+[A-Z][a-z]+\b"
)


def looks_like_pii(raw: str) -> Optional[str]:
    """Return a short reason if `raw` looks like real personal data, else None.

    This is intentionally conservative and only used to keep the mock form
    synthetic; it is not a production-grade PII detector.
    """
    if _EMAIL.search(raw):
        return "an email address"
    if _SSNISH.search(raw):
        return "an identifier formatted like a government ID"
    if _PHONE.search(raw) or _LONG_DIGITS.search(raw):
        return "a long phone/account-style number"
    if _NAMEISH.search(raw):
        return "a personal name"
    return None


# ---------------------------------------------------------------------------
# Word-number helper (used by age / severity)
# ---------------------------------------------------------------------------
_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}


def parse_integer(raw: str) -> Optional[int]:
    """Extract the first integer from a short utterance.

    Accepts '34', '34 years', 'age 34', 'seven', '7/10'. Returns None when no
    integer can be found. Deliberately does NOT guess from arbitrary text.
    """
    text = str(raw).strip().lower()
    m = re.search(r"\b(\d{1,3})\b", text)
    if m:
        return int(m.group(1))
    for word, num in _WORD_NUMBERS.items():
        if re.search(r"\b" + word + r"\b", text):
            return num
    return None


# ---------------------------------------------------------------------------
# Individual validators
# ---------------------------------------------------------------------------
_PATIENT_REF = re.compile(r"^PT-(\d{4})$", re.IGNORECASE)


def validate_patient_ref(raw: str) -> ValidationResult:
    """Synthetic patient token: exactly 'PT-' followed by four digits."""
    text = str(raw).strip().upper()
    pii = looks_like_pii(str(raw))
    if pii:
        return ValidationResult(
            False, error="That looks like " + pii + ".",
            hint="Use a synthetic token such as PT-1042. Never enter real patient details.")
    m = _PATIENT_REF.match(text)
    if not m:
        return ValidationResult(
            False, error="'%s' is not a valid synthetic patient reference." % str(raw).strip(),
            hint="Format: PT- plus four digits, e.g. PT-1042.")
    return ValidationResult(True, value="PT-" + m.group(1))


def validate_text(raw: str, label: str = "value", min_len: int = 3,
                  max_len: int = 200) -> ValidationResult:
    """Generic non-empty free text with a length bound and a PII guard."""
    text = str(raw).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) < min_len:
        return ValidationResult(
            False, error="The %s is too short." % label,
            hint="Please describe it in at least %d characters." % min_len)
    if len(text) > max_len:
        return ValidationResult(
            False, error="The %s is too long (limit %d characters)." % (label, max_len),
            hint="Please shorten it.")
    pii = looks_like_pii(text)
    if pii:
        return ValidationResult(
            False, error="That looks like " + pii + ".",
            hint="Do not include personal identifiers in the mock form.")
    return ValidationResult(True, value=text)


_UNITS = {
    "h": "hour", "hr": "hour", "hrs": "hour", "hour": "hour", "hours": "hour",
    "d": "day", "day": "day", "days": "day",
    "w": "week", "wk": "week", "wks": "week", "week": "week", "weeks": "week",
    "m": "month", "mo": "month", "month": "month", "months": "month",
    "y": "year", "yr": "year", "yrs": "year", "year": "year", "years": "year",
}
_DURATION = re.compile(
    r"\b(\d{1,3})\s*([a-zA-Z]+)\b"
)
_SINCE = re.compile(r"\b(since\s+(?:yesterday|today|monday|tuesday|wednesday|"
                    r"thursday|friday|saturday|sunday|last\s+\w+))\b", re.IGNORECASE)


def validate_duration(raw: str) -> ValidationResult:
    """Normalise a symptom duration, e.g. '3 days', '2 wks', 'since Monday'."""
    text = str(raw).strip().lower()
    m = _SINCE.search(text)
    if m:
        return ValidationResult(True, value=m.group(1).lower())
    m = _DURATION.search(text)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        if unit in _UNITS and 1 <= n <= 999:
            canon = _UNITS[unit]
            return ValidationResult(True, value="%d %s%s" % (n, canon, "" if n == 1 else "s"))
    return ValidationResult(
        False, error="I could not read a duration from '%s'." % str(raw).strip(),
        hint="Try a number and a unit, e.g. '3 days', '2 weeks', or 'since Monday'.")


def validate_age(raw: str) -> ValidationResult:
    n = parse_integer(raw)
    if n is None:
        return ValidationResult(
            False, error="'%s' is not a number." % str(raw).strip(),
            hint="Please give an age as a number, e.g. 34.")
    if not (0 <= n <= 120):
        return ValidationResult(
            False, error="Age %d is outside the accepted range 0-120." % n,
            hint="Please give an age between 0 and 120.")
    return ValidationResult(True, value=n)


def validate_severity(raw: str) -> ValidationResult:
    n = parse_integer(raw)
    if n is None:
        return ValidationResult(
            False, error="'%s' is not a severity score." % str(raw).strip(),
            hint="Please rate severity as a whole number from 1 (mild) to 10 (severe).")
    if not (1 <= n <= 10):
        return ValidationResult(
            False, error="Severity %d is outside the 1-10 scale." % n,
            hint="Please use a whole number from 1 to 10.")
    return ValidationResult(True, value=n)


_NONE_WORDS = {"none", "no", "nil", "n/a", "na", "nothing", "no allergies",
               "no known allergies", "nka", "no medications", "no meds", "skip"}


def validate_list_field(raw: str, label: str, allow_skip: bool = False
                        ) -> ValidationResult:
    """Parse a comma/and-separated list, or an explicit 'none'.

    Returns [] for an explicit 'none'. An empty or junk answer for a required
    safety field is rejected rather than silently treated as 'none'.
    """
    text = str(raw).strip().lower()
    if not text:
        return ValidationResult(
            False, error="The %s field cannot be blank." % label,
            hint="Please list the items, or say 'none' explicitly.")
    if text in _NONE_WORDS or re.fullmatch(r"(?:no|not?|without)\s+(?:any\s+)?\w+", text):
        if text == "skip":
            if allow_skip:
                return ValidationResult(True, value=None, hint="skipped")
            return ValidationResult(
                False, error="%s is a required field and cannot be skipped." % label,
                hint="Please answer, or say 'none' explicitly.")
        return ValidationResult(True, value=[])
    if text.startswith("skip") and allow_skip:
        return ValidationResult(True, value=None, hint="skipped")
    parts = re.split(r"[,;/]|\band\b|\bplus\b", text)
    items: List[str] = []
    for p in parts:
        p = re.sub(r"\b(?:i|am|have|allergic|to|taking|take|use|using|my)\b", " ",
                   p, flags=re.IGNORECASE)
        p = re.sub(r"\s+", " ", p).strip(" .-")
        if p and len(p) <= 60:
            items.append(p)
    items = list(dict.fromkeys(items))
    pii = looks_like_pii(str(raw))
    if pii:
        return ValidationResult(
            False, error="That looks like " + pii + ".",
            hint="Use generic item names only, e.g. 'penicillin'.")
    if not items:
        return ValidationResult(
            False, error="I could not read any items for %s." % label,
            hint="List items separated by commas, or say 'none'.")
    return ValidationResult(True, value=items)


DEPARTMENTS = (
    "general medicine", "cardiology", "dermatology", "orthopedics",
    "pediatrics", "ent", "ophthalmology", "neurology", "gastroenterology",
)


def validate_enum(raw: str, choices=DEPARTMENTS, label: str = "department",
                  allow_skip: bool = True) -> ValidationResult:
    text = str(raw).strip().lower()
    if text in ("skip", "no preference", "none", "any") and allow_skip:
        return ValidationResult(True, value=None, hint="skipped")
    for c in choices:
        if text == c or (len(c) > 3 and c in text) or (len(text) > 3 and text in c):
            return ValidationResult(True, value=c)
    return ValidationResult(
        False, error="'%s' is not a recognised %s." % (str(raw).strip(), label),
        hint="Choose one of: " + ", ".join(choices) + " (or say 'skip').")
