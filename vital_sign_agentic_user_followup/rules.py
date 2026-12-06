"""Deterministic safety/routing rule engine."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from enum import IntEnum

class Level(IntEnum):
    NORMAL = 0
    ABNORMAL = 1
    SEVERE = 2

@dataclass
class Finding:
    vital: str
    value: float
    level: Level
    reason: str
    direction: str = ""
    personalized: bool = False

@dataclass
class Assessment:
    level: Level = Level.NORMAL
    findings: list[Finding] = field(default_factory=list)
    combination_reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    invalid: list[tuple[str, float]] = field(default_factory=list)
    rulebook_version: str = ""

def load_rulebook(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def validate_expected(rulebook: dict, expected: dict) -> None:
    for vital, value in expected.items():
        if vital not in rulebook["vitals"]:
            raise ValueError(f"unknown vital: {vital}")
        # Baseline is now an average (scalar). Keep support for the old pair.
        if isinstance(value, (list, tuple)):
            lo, hi = value
            if lo > hi:
                raise ValueError(f"range inverted for {vital}: {value}")
            rule = rulebook["vitals"][vital]
            sl, sh = rule.get("severe_low"), rule.get("severe_high")
            if sl is not None and lo <= sl:
                raise ValueError(f"personal range for {vital} reaches severe-low threshold")
            if sh is not None and hi >= sh:
                raise ValueError(f"personal range for {vital} reaches severe-high threshold")

def _classify_one(vital: str, value: float, rule: dict, personal, personal_range=None) -> Finding:
    lo, hi = rule["normal"]
    sl, sh = rule.get("severe_low"), rule.get("severe_high")
    unit = rule.get("unit", "")
    label = f"{vital.upper()} {value:g} {unit}".strip()

    # Safety thresholds always take priority over personalization.
    if sl is not None and value <= sl:
        return Finding(vital, value, Level.SEVERE,
                       f"{label} is at or below the severe limit ({sl})", "low")
    if sh is not None and value >= sh:
        return Finding(vital, value, Level.SEVERE,
                       f"{label} is at or above the severe limit ({sh})", "high")
    if lo <= value <= hi:
        return Finding(vital, value, Level.NORMAL,
                       f"{label} is within the general reference range ({lo}-{hi})")

    direction = "low" if value < lo else "high"

    if isinstance(personal, (list, tuple)):
        pmin, pmax = personal
    else:
        pmin, pmax = (personal_range if personal_range is not None else (None, None))

    if pmin is not None and pmin <= value <= pmax:
        avg_text = f"{personal:.2f}" if isinstance(personal, (int, float)) else f"{personal}"
        return Finding(
            vital, value, Level.NORMAL,
            f"{label} is {direction} versus the general reference range "
            f"({lo}-{hi}) but close to this patient's weekly baseline average "
            f"({avg_text})",
            direction, personalized=True
        )

    return Finding(vital, value, Level.ABNORMAL,
                   f"{label} is {direction} (general reference {lo}-{hi}); "
                   f"weekly baseline average is {personal:.2f}" if isinstance(personal, (int, float))
                   else f"{label} is {direction} (general reference {lo}-{hi})",
                   direction)

def assess(vitals: dict, rulebook: dict, expected: dict | None = None,
           expected_ranges: dict | None = None) -> Assessment:
    expected = expected or {}
    expected_ranges = expected_ranges or {}
    validate_expected(rulebook, expected)
    a = Assessment(rulebook_version=rulebook.get("version", ""))

    for vital, rule in rulebook["vitals"].items():
        value = vitals.get(vital)
        if value is None:
            a.missing.append(vital)
            continue
        pmin, pmax = rule["plausible"]
        if not (pmin <= value <= pmax):
            a.invalid.append((vital, value))
            continue
        a.findings.append(
            _classify_one(vital, value, rule,
                          expected.get(vital),
                          expected_ranges.get(vital))
        )

    level = max((f.level for f in a.findings), default=Level.NORMAL)
    abnormal = {f.vital for f in a.findings if f.level >= Level.ABNORMAL}

    for combo in rulebook.get("combination_rules", []):
        if set(combo["if_abnormal_all"]) <= abnormal:
            a.combination_reasons.append(combo["reason"])
            level = max(level, Level[combo["escalate_to"]])

    a.level = level
    return a
