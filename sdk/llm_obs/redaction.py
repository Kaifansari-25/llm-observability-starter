"""Small, conservative PII redaction helpers used before telemetry export."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?91[-.\s]?)?[6-9]\d{9}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)


def redact_pii(value: str) -> str:
    """Mask common customer-support PII in text."""

    redacted = _EMAIL.sub("[REDACTED_EMAIL]", value)
    redacted = _PHONE.sub("[REDACTED_PHONE]", redacted)
    return _PAN.sub("[REDACTED_PAN]", redacted)
