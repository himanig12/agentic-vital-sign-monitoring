"""Phone calls for urgent alerts.

If Twilio is configured, a real automated voice call is placed and the
message is read out. Otherwise the call is SIMULATED (logged only).

Configure with environment variables (or a notify_config.json file next to
this one, same keys; it is in .gitignore because it holds secrets):

    TWILIO_ACCOUNT_SID   ACxxxxxxxx...
    TWILIO_AUTH_TOKEN    your auth token
    TWILIO_FROM_NUMBER   your Twilio number, e.g. +1xxxxxxxxxx
    DEFAULT_COUNTRY_CODE +91 (used for 10-digit numbers without a code)

Trial accounts can only call verified numbers. Test ONLY with your own
numbers: never with real family members' numbers.
"""
from __future__ import annotations

import json
import logging
import os
import re
from xml.sax.saxutils import escape

_log = logging.getLogger("vital_agent.notify")
HERE = os.path.dirname(os.path.abspath(__file__))


def _config() -> dict:
    cfg = {}
    path = os.path.join(HERE, "notify_config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER", "DEFAULT_COUNTRY_CODE"):
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    return cfg


def calls_enabled() -> bool:
    c = _config()
    return all(c.get(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER"))


def to_e164(phone: str, default_cc: str = "+91") -> str | None:
    """'9876543210' -> '+919876543210'. Returns None if it does not look like a number."""
    if not phone:
        return None
    p = re.sub(r"[^\d+]", "", str(phone))
    if p.startswith("+"):
        return p if 8 <= len(p) <= 16 else None
    if p.startswith("00"):
        return "+" + p[2:]
    if len(p) == 11 and p.startswith("0"):
        p = p[1:]
    return (default_cc + p) if len(p) == 10 else None


def call(to_name: str, phone: str, text: str) -> str:
    """Place a voice call that reads `text` twice. Returns a log line."""
    cfg = _config()
    number = to_e164(phone, cfg.get("DEFAULT_COUNTRY_CODE", "+91"))
    if not calls_enabled():
        line = f"[SIMULATED CALL] To {to_name or 'contact'} ({phone or 'no number'}): {text}"
        _log.info(line)
        return line
    if number is None:
        return f"[CALL FAILED] {to_name}: invalid phone number '{phone}'"
    try:
        from twilio.rest import Client
    except ImportError:
        return "[CALL FAILED] twilio package not installed (pip install twilio)"
    say = escape(text)
    twiml = (f'<Response><Say language="en-IN">{say}</Say><Pause length="1"/>'
             f'<Say language="en-IN">I repeat. {say}</Say></Response>')
    try:
        c = Client(cfg["TWILIO_ACCOUNT_SID"], cfg["TWILIO_AUTH_TOKEN"]).calls.create(
            to=number, from_=cfg["TWILIO_FROM_NUMBER"], twiml=twiml)
        line = f"[CALL PLACED] To {to_name} ({number}), call id {c.sid}"
    except Exception as e:  # keep the app running if the call fails
        line = f"[CALL FAILED] To {to_name} ({number}): {e}"
    _log.info(line)
    return line
