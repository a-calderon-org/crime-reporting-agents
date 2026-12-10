"""Bounded checks that keep recognizable secrets out of trace metadata.

These are structural heuristics, not a secret scanner. They reject known
credential-bearing structures and recognizable token shapes; an arbitrary secret
without such a shape is not detected. Whoever builds a record remains
responsible for sanitizing its values.
"""

import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

MAX_SUMMARY_LENGTH = 500

_NAMED_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9])(?:password|passwd|secret|api[_-]?key|access[_-]?key|"
    r"account[_-]?key|private[_-]?key|(?:access|auth|refresh|session|api)[_-]?token|"
    r"authorization|cookie)[\"']?\s*[=:]\s*\S"
    r"|(?<![A-Za-z0-9_-])(?:token|pwd)[\"']?\s*[=:]\s*\S"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"
    r"|[a-z][a-z0-9+.-]*://[^/\s?#]*@"
    r"|[?&](?:sig|signature|token|key|x-amz-signature|x-amz-credential|"
    r"x-amz-security-token|x-goog-signature)="
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_TOKEN_SHAPE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,})"
)


# Mapping keys, compared without case or punctuation.
_SENSITIVE_KEY_PARTS = (
    "accesskey",
    "accesstoken",
    "accountkey",
    "apikey",
    "apitoken",
    "authorization",
    "authtoken",
    "bearertoken",
    "cookie",
    "credential",
    "hftoken",
    "passwd",
    "password",
    "privatekey",
    "refreshtoken",
    "secret",
    "sessiontoken",
)
# Matched only as a whole key: "token" is part of options such as "eos_token_id".
_SENSITIVE_KEYS = (
    "auth",
    "bearer",
    "pwd",
    "token",
    # Raw payloads rather than conditions.
    "environ",
    "providerresponse",
    "rawresponse",
    "responsebody",
    "stacktrace",
    "traceback",
)


# A name-value pair led by one of these is an authentication header.
_AUTHENTICATION_HEADERS = (
    "apikey",
    "authorization",
    "cookie",
    "proxyauthorization",
    "setcookie",
    "xapikey",
    "xauthtoken",
)


def reject_sensitive_content(value: Any, name: str) -> None:
    """Check everything reachable from ``value``; sensitive text is never echoed.

    Dataclass fields, tuples and mappings are traversed at any depth. Strings,
    including mapping keys, are checked for credential forms. Mapping keys that
    name a credential or a raw payload are rejected, as are authentication
    headers written as name-value pairs. Anything that is not
    plain immutable data, such as an exception or a mutable container, is
    rejected with ``TypeError``.
    """
    if value is None or type(value) in (bool, int, float):
        return
    if isinstance(value, str):
        if _NAMED_CREDENTIAL.search(value) or _TOKEN_SHAPE.search(value):
            raise ValueError(f"{name} must not embed credentials")
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            reject_sensitive_content(getattr(value, item.name), f"{name}.{item.name}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            reject_sensitive_content(key, f"{name} key")
            _reject_sensitive_key(key, name)
            reject_sensitive_content(item, f"{name} value")
    elif isinstance(value, tuple):
        if (
            len(value) == 2
            and all(isinstance(item, str) for item in value)
            and _normalized(value[0]) in _AUTHENTICATION_HEADERS
        ):
            raise ValueError(f"{name} must not carry an authentication header")
        for item in value:
            reject_sensitive_content(item, f"{name} item")
    else:
        raise TypeError(f"{name} holds the unsupported type {type(value).__name__}")


def _normalized(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _reject_sensitive_key(key: Any, name: str) -> None:
    normalized = _normalized(key)
    if normalized in _SENSITIVE_KEYS or any(part in normalized for part in _SENSITIVE_KEY_PARTS):
        raise ValueError(f"{name} must not carry credentials or raw payloads under a key")


def require_summary(value: Any, name: str) -> str:
    """Return a short, single-line, human-readable text without visible secrets.

    The length and single-line limits keep stack traces, response bodies and
    environment dumps out; they do not sanitize the text.
    """
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip() or not value.isprintable() or len(value) > MAX_SUMMARY_LENGTH:
        raise ValueError(
            f"{name} must be a non-blank single line of at most {MAX_SUMMARY_LENGTH} characters"
        )
    reject_sensitive_content(value, name)
    return value
