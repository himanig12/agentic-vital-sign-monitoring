"""Multi-dimension confidence for the clinical assessment.

The rule engine decides the SEVERITY. This module answers a different
question: *how much evidence supports that assessment, and where is it weak?*

Six dimensions, each a score in [0, 1] with human-readable reasons:

    C_B  basic / individual evidence   Is each vital clearly on one side of its
                                       normal-range boundary, or borderline?
    C_T  temporal evidence             Is there enough recent, stable history
                                       to judge this reading against?
    C_X  cross-vital interaction       Do the abnormal vitals form a
                                       physiologically coherent picture?
    C_H  habit / context support       Is the context that changes the meaning
                                       of an abnormal vital known (resting,
                                       fasting, exercise, caffeine, condition)?
    C_S  severity / progression        Is the severity level stable, or is a
                                       value near the urgent threshold / worsening?
    C_M  measurement reliability       Is the reading itself trustworthy
                                       (plausible, consistent, measured properly)?

There is deliberately no C_LLM: the LLM never decides clinical truth, it only
explains the final structured assessment.

Confidence never changes the rule-engine level. A low score triggers
targeted retrieval / structured verification (see ``verify``) and is shown in
the report so the reader knows what the assessment rests on.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from statistics import mean, pstdev

from rules import Level

VITALS = ["sbp", "dbp", "hr", "rr", "spo2", "bgl"]

DIMENSIONS = {
    "C_B": "Basic / individual evidence",
    "C_T": "Temporal evidence",
    "C_X": "Cross-vital interaction",
    "C_H": "Habit / context support",
    "C_S": "Severity / progression",
    "C_M": "Measurement reliability",
}

# Context that changes the meaning of each vital when it is abnormal.
CONTEXT_NEEDED = {
    "sbp": ["rested", "caffeine"],
    "dbp": ["rested", "caffeine"],
    "hr": ["rested", "exercise", "caffeine"],
    "rr": ["rested", "symptoms"],
    "spo2": ["symptoms"],
    "bgl": ["fasting"],
}

# Context answers that plausibly explain a HIGH reading as transient.
EXPLAINS_HIGH = {
    "sbp": {"caffeine": "yes", "rested": "no", "exercise": "yes"},
    "dbp": {"caffeine": "yes", "rested": "no"},
    "hr": {"exercise": "yes", "caffeine": "yes", "rested": "no"},
    "rr": {"exercise": "yes", "rested": "no"},
    "bgl": {"fasting": "no"},
}

# Conditions that are relevant background for a vital (simple keyword match).
CONDITION_LINKS = {
    "sbp": ["hypertension", "kidney", "hypothyroid"],
    "dbp": ["hypertension", "kidney", "hypothyroid"],
    "hr": ["anemia", "anaemia", "hypothyroid", "thyroid"],
    "rr": ["asthma", "copd", "anemia"],
    "spo2": ["asthma", "copd"],
    "bgl": ["diabetes"],
}

# Pairs of vitals that are physiologically linked, so abnormal together is coherent.
LINKED_PAIRS = {
    frozenset(p) for p in [
        ("spo2", "rr"), ("spo2", "hr"), ("rr", "hr"), ("sbp", "dbp"),
        ("sbp", "hr"), ("dbp", "hr"), ("bgl", "hr"), ("bgl", "rr"),
    ]
}

# Follow-up question to ask when a context item is missing.
CONTEXT_QUESTIONS = {
    "rested": "Was this reading taken after sitting quietly for at least 5 minutes?",
    "caffeine": "Did you have coffee, tea or another caffeinated drink in the 30 minutes before measuring?",
    "exercise": "Did you do any physical activity in the 30 minutes before measuring?",
    "fasting": "Was the glucose reading taken fasting (no food for at least 8 hours)?",
    "symptoms": "Do you currently have shortness of breath, chest discomfort, or dizziness?",
    "repeated": "If you measure again now, is the value similar?",
}

ACTIONS = {
    "C_B": "Structured verification: borderline value, a repeat measurement is needed to confirm which side of the boundary it is on.",
    "C_T": "Targeted retrieval: pulled the extended reading history from the database to re-estimate the trend and variability.",
    "C_X": "Structured verification: checked the combination against known physiological links and retrieved knowledge for the vital pair.",
    "C_H": "Targeted retrieval: looked up the patient's conditions and the relevant knowledge, and identified the missing measurement context to ask about.",
    "C_S": "Structured verification: compared each value with the urgent threshold and with its recent trend; severity is never lowered.",
    "C_M": "Structured verification: plausibility and consistency checks on the raw reading; a re-measurement is requested.",
}


@dataclass
class DimensionScore:
    key: str
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)
    vitals: list[str] = field(default_factory=list)   # vitals responsible for weakness
    missing_context: list[str] = field(default_factory=list)


@dataclass
class ConfidenceProfile:
    dims: dict[str, DimensionScore]
    threshold: float = 0.6
    high: float = 0.8

    @property
    def weak(self) -> list[str]:
        w = [k for k, d in self.dims.items() if d.score < self.threshold]
        return sorted(w, key=lambda k: self.dims[k].score)

    @property
    def overall(self) -> float:
        # Weakest-link: an assessment is only as well supported as its weakest dimension.
        return min(d.score for d in self.dims.values())

    def label(self, score: float | None = None) -> str:
        s = self.overall if score is None else score
        if s >= self.high:
            return "High"
        if s >= self.threshold:
            return "Moderate"
        return "Low"

    @property
    def sufficient(self) -> bool:
        return not self.weak

    def vector(self) -> dict[str, float]:
        return {k: round(d.score, 2) for k, d in self.dims.items()}

    def to_dict(self) -> dict:
        return {
            "vector": self.vector(),
            "overall": round(self.overall, 2),
            "label": self.label(),
            "weak": self.weak,
            "dims": {k: asdict(d) for k, d in self.dims.items()},
        }


# --------------------------------------------------------------------------
def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _cfg(rulebook):
    c = rulebook.get("confidence", {})
    return {
        "threshold": c.get("threshold", 0.6),
        "high": c.get("high", 0.8),
        "margin": c.get("margin", {"sbp": 5, "dbp": 4, "hr": 5, "rr": 2, "spo2": 1.5, "bgl": 10}),
        "target": c.get("history_days_target", 7),
        "stale": c.get("stale_after_days", 14),
    }


def _yn(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"yes", "y", "true", "1"} or s.startswith("yes"):
        return "yes"
    if s in {"no", "n", "false", "0"} or s.startswith("no"):
        return "no"
    return None


def normalise_context(context: dict | None) -> dict:
    """Keep only recognised keys with yes/no values (unknown -> absent)."""
    out = {}
    for k, v in (context or {}).items():
        if k in CONTEXT_QUESTIONS:
            y = _yn(v)
            if y:
                out[k] = y
    return out


def _abnormal(assessment):
    return [f for f in assessment.findings if f.level >= Level.ABNORMAL]


def _of_interest(assessment):
    """Abnormal findings plus 'personalized normal' ones (outside general range)."""
    return [f for f in assessment.findings if f.level >= Level.ABNORMAL or f.personalized]


def _series(history, vital):
    return [float(r["vitals"][vital]) for r in history if r.get("vitals", {}).get(vital) is not None]


# ------------------------------------------------------------------ C_B
def _c_b(vitals, assessment, rulebook, cfg):
    reasons, weak, scores = [], [], []
    for f in assessment.findings:
        rule = rulebook["vitals"][f.vital]
        lo, hi = rule["normal"]
        plo, phi = rule["plausible"]
        bounds = [b for b in (lo, hi) if b not in (plo, phi)]
        if not bounds:
            continue
        d = min(abs(f.value - b) for b in bounds)
        m = cfg["margin"].get(f.vital, 1)
        c = _clip(0.5 + 0.5 * d / m, 0.5, 1.0)
        scores.append(c)
        if c < 0.75:
            weak.append(f.vital)
            reasons.append(f"{f.vital.upper()} {f.value:g} is within {d:g} of the normal-range edge "
                           f"({lo}-{hi}); normal reading-to-reading variation is about ±{m}.")
    score = min(scores) if scores else 0.5
    if not scores:
        reasons.append("No usable vital-sign values.")
    elif not weak:
        reasons.append("Every vital is clearly inside or clearly outside its normal range.")
    return DimensionScore("C_B", DIMENSIONS["C_B"], score, reasons, weak)


# ------------------------------------------------------------------ C_T
def _c_t(history, profile_baseline_days, reference_date, cfg, extended=False):
    reasons = []
    n = profile_baseline_days
    coverage = _clip(n / cfg["target"])
    if n < cfg["target"]:
        reasons.append(f"Only {n} usable day(s) of history for the personal baseline (target {cfg['target']}).")

    dates = sorted(r["date"] for r in history if r.get("date"))
    if dates:
        last = date.fromisoformat(dates[-1])
        gap = (reference_date - last).days
        recency = 1.0 if gap <= cfg["stale"] else _clip(1 - (gap - cfg["stale"]) / 120, 0.4, 1.0)
        if gap > cfg["stale"]:
            reasons.append(f"The most recent earlier reading is {gap} days old, so the baseline may be out of date.")
    else:
        recency = 0.4
        reasons.append("No earlier readings are stored for this patient.")

    cvs = []
    for v in VITALS:
        s = _series(history, v)
        if len(s) >= 3 and mean(s):
            cvs.append(pstdev(s) / abs(mean(s)))
    stability = _clip(1 - 4 * mean(cvs), 0.4, 1.0) if cvs else 0.5
    if cvs and stability < 0.8:
        reasons.append("Past readings vary a lot from day to day, so the baseline is less precise.")

    score = coverage * recency * stability
    if extended:
        reasons.append(f"Re-estimated using the extended history ({len(dates)} stored readings).")
    if not reasons:
        reasons.append(f"{n} recent, consistent days of history support the personal baseline.")
    return DimensionScore("C_T", DIMENSIONS["C_T"], _clip(score), reasons)


# ------------------------------------------------------------------ C_X
def _c_x(vitals, assessment):
    reasons, weak = [], []
    score = 1.0
    ab = {f.vital: f for f in _abnormal(assessment)}

    sbp, dbp = vitals.get("sbp"), vitals.get("dbp")
    if sbp is not None and dbp is not None:
        if sbp <= dbp:
            score *= 0.3
            weak += ["sbp", "dbp"]
            reasons.append("Systolic BP is not higher than diastolic BP, which is physiologically inconsistent.")
        elif not (20 <= sbp - dbp <= 100):
            score *= 0.7
            weak += ["sbp", "dbp"]
            reasons.append(f"Pulse pressure ({sbp - dbp:g} mmHg) is outside the usual 20-100 mmHg.")

    if "spo2" in ab and ab["spo2"].direction == "low" and "rr" not in ab and "hr" not in ab:
        score *= 0.55
        weak.append("spo2")
        reasons.append("Low SpO2 without any change in breathing rate or heart rate is an unusual combination "
                       "(often a probe/finger-placement problem).")

    if len(ab) >= 2:
        names = list(ab)
        linked = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if frozenset((a, b)) in LINKED_PAIRS]
        unlinked = [v for v in names if not any(v in p for p in linked)]
        if linked:
            reasons.append("Abnormal vitals are physiologically linked (" +
                           ", ".join(f"{a.upper()}+{b.upper()}" for a, b in linked) +
                           "), so they support each other.")
        if unlinked:
            score *= 0.75
            weak += unlinked
            reasons.append("Abnormal " + ", ".join(v.upper() for v in unlinked) +
                           " is not explained by the other abnormal vitals; it may be a separate issue.")
    if assessment.combination_reasons:
        reasons.append("A combination rule fired, which is a coherent multi-vital pattern.")
    if not reasons:
        reasons.append("No conflicting combination of vitals.")
    return DimensionScore("C_X", DIMENSIONS["C_X"], _clip(score), reasons, sorted(set(weak)))


# ------------------------------------------------------------------ C_H
def _c_h(assessment, profile, context):
    reasons, weak, missing, scores = [], [], [], []
    conds = " ".join(profile.conditions).lower() if profile else ""
    for f in _of_interest(assessment):
        need = CONTEXT_NEEDED.get(f.vital, [])
        known = [k for k in need if k in context]
        c = 0.4 + 0.6 * (len(known) / len(need) if need else 1)
        linked = [w for w in CONDITION_LINKS.get(f.vital, []) if w in conds]
        if linked:
            c += 0.15
            reasons.append(f"{f.vital.upper()}: recorded condition ({', '.join(profile.conditions)}) is relevant background.")
        if f.personalized:
            c += 0.2
            reasons.append(f"{f.vital.upper()}: this value is usual for this patient (personal baseline).")
        if f.direction == "high":
            for k, ans in EXPLAINS_HIGH.get(f.vital, {}).items():
                if context.get(k) == ans:
                    reasons.append(f"{f.vital.upper()}: context ({k} = {ans}) may explain a temporarily high value.")
        miss = [k for k in need if k not in context]
        if miss:
            missing += miss
            reasons.append(f"{f.vital.upper()}: unknown context: {', '.join(miss)}.")
        c = _clip(c)
        scores.append(c)
        if c < 0.75:
            weak.append(f.vital)
    if not scores:
        return DimensionScore("C_H", DIMENSIONS["C_H"], 1.0,
                              ["All vitals are in range, so no extra context is needed to interpret them."])
    return DimensionScore("C_H", DIMENSIONS["C_H"], min(scores), reasons, weak,
                          list(dict.fromkeys(missing)))


# ------------------------------------------------------------------ C_S
def _slope(values):
    n = len(values)
    if n < 3:
        return 0.0
    xs = range(n)
    mx, my = mean(xs), mean(values)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / den if den else 0.0


def _c_s(assessment, rulebook, history, cfg):
    reasons, weak, scores = [], [], []
    for f in assessment.findings:
        rule = rulebook["vitals"][f.vital]
        lo, hi = rule["normal"]
        sl, sh = rule.get("severe_low"), rule.get("severe_high")
        m = cfg["margin"].get(f.vital, 1)
        c = 1.0
        if f.level == Level.SEVERE:
            lim = sl if f.direction == "low" else sh
            if lim is not None and abs(f.value - lim) < m:
                c = 0.7
                reasons.append(f"{f.vital.upper()} {f.value:g} is only just past the urgent limit ({lim}); "
                               f"still treated as urgent for safety.")
        else:
            # how close to the urgent limit on the side the value sits
            for lim, edge in ((sh, hi), (sl, lo)):
                if lim is None:
                    continue
                gap = abs(lim - edge)
                d = abs(lim - f.value)
                if gap and d < 0.25 * gap and ((lim == sh and f.value > hi) or (lim == sl and f.value < lo)):
                    c = min(c, _clip(0.4 + 0.6 * d / (0.25 * gap)))
                    reasons.append(f"{f.vital.upper()} {f.value:g} is close to the urgent limit ({lim}).")
            if f.level == Level.ABNORMAL:
                # Trend of the PRIOR readings only, so today's jump alone is not
                # mistaken for a steady progression.
                s = _series(history, f.vital)[-5:]
                slope = _slope(s)
                worsening = (f.direction == "high" and slope > 0.25 * m) or \
                            (f.direction == "low" and slope < -0.25 * m)
                if worsening:
                    c = min(c, 0.55)
                    reasons.append(f"{f.vital.upper()} has been moving steadily in the abnormal direction "
                                   f"over recent readings (progression).")
        scores.append(c)
        if c < 0.75:
            weak.append(f.vital)
    if not reasons:
        reasons.append("Severity level is clear-cut and recent readings show no worsening trend.")
    return DimensionScore("C_S", DIMENSIONS["C_S"], min(scores) if scores else 0.5, reasons, weak)


# ------------------------------------------------------------------ C_M
def _c_m(vitals, assessment, profile, context, cfg):
    reasons, weak = [], []
    score = 1.0
    if assessment.missing:
        score *= 1 - 0.1 * len(assessment.missing)
        reasons.append("Not measured: " + ", ".join(v.upper() for v in assessment.missing) + ".")
    for v, val in assessment.invalid:
        score *= 0.5
        weak.append(v)
        reasons.append(f"{v.upper()} {val:g} is outside the physically plausible range and was ignored.")
    sbp, dbp = vitals.get("sbp"), vitals.get("dbp")
    if sbp is not None and dbp is not None and sbp <= dbp:
        score *= 0.4
        weak += ["sbp", "dbp"]
        reasons.append("Systolic ≤ diastolic suggests a cuff/entry error.")

    # isolated spike versus personal baseline
    if profile and profile.baseline_range:
        z = {}
        for f in assessment.findings:
            rng = profile.baseline_range.get(f.vital)
            base = profile.baseline.get(f.vital)
            if rng is None or base is None:
                continue
            sd = max((rng[1] - rng[0]) / 2, cfg["margin"].get(f.vital, 1))
            z[f.vital] = abs(f.value - base) / sd
        spikes = [v for v, s in z.items() if s > 4]
        calm = [v for v, s in z.items() if s <= 1.5]
        if len(spikes) == 1 and len(calm) >= len(z) - 1 and len(z) >= 3:
            score *= 0.7
            weak += spikes
            reasons.append(f"{spikes[0].upper()} jumped far from this patient's usual value while every other "
                           f"vital is unchanged; an isolated jump is often a measurement error.")

    ab = {f.vital: f for f in _abnormal(assessment)}
    if "spo2" in ab and ab["spo2"].direction == "low" and "rr" not in ab and "hr" not in ab:
        score *= 0.55
        weak.append("spo2")
        reasons.append("Isolated low SpO2: cold fingers, nail polish or movement can give falsely low values.")

    if any(v in ab for v in ("sbp", "dbp", "hr", "rr")):
        r = context.get("rested")
        if r == "no":
            score *= 0.75
            reasons.append("The reading was not taken at rest, which can raise BP, HR and RR.")
        elif r is None:
            score *= 0.85
            reasons.append("It is not known whether the reading was taken at rest.")
    if context.get("repeated") == "yes":
        score = min(1.0, score * 1.15)
        reasons.append("A repeat measurement gave a similar value.")
    if not reasons:
        reasons.append("Reading is complete, plausible and internally consistent.")
    return DimensionScore("C_M", DIMENSIONS["C_M"], _clip(score), reasons, sorted(set(weak)))


# ==========================================================================
def compute_confidence(vitals, assessment, profile, rulebook, *, context=None,
                       history=None, baseline_days=None, reference_date=None,
                       extended=False) -> ConfidenceProfile:
    cfg = _cfg(rulebook)
    context = normalise_context(context)
    reference_date = reference_date or date.today()
    ref_iso = reference_date.isoformat()
    history = [r for r in (history if history is not None else (profile.history if profile else []))
               if r.get("date") != ref_iso]
    if baseline_days is None:
        baseline_days = min(len({r["date"] for r in history if r.get("severity") != "SEVERE"}), cfg["target"])

    dims = {
        "C_B": _c_b(vitals, assessment, rulebook, cfg),
        "C_T": _c_t(history, baseline_days, reference_date, cfg, extended),
        "C_X": _c_x(vitals, assessment),
        "C_H": _c_h(assessment, profile, context),
        "C_S": _c_s(assessment, rulebook, history, cfg),
        "C_M": _c_m(vitals, assessment, profile, context, cfg),
    }
    for d in dims.values():
        d.score = round(d.score, 3)
    return ConfidenceProfile(dims, cfg["threshold"], cfg["high"])


@dataclass
class VerificationResult:
    initial: ConfidenceProfile
    final: ConfidenceProfile
    log: list[dict] = field(default_factory=list)
    extra_retrieved: list[str] = field(default_factory=list)
    question_key: str | None = None

    def to_dict(self):
        return {
            "initial": self.initial.to_dict(),
            "final": self.final.to_dict(),
            "log": self.log,
            "question_key": self.question_key,
        }


def verify(conf: ConfidenceProfile, *, vitals, assessment, profile, rulebook, context,
           store=None, retriever=None, reference_date=None) -> VerificationResult:
    """Confidence analysis -> weak dimension -> targeted action -> recalculate.

    One verification pass (as in the architecture diagram). Actions only ever
    add evidence; they never change the rule-engine severity.
    """
    reference_date = reference_date or date.today()
    context = normalise_context(context)
    weak = conf.weak
    if not weak:
        return VerificationResult(conf, conf, [{"dimension": "-", "action": "All dimensions sufficient; no verification needed."}])

    log, extra = [], []
    history = None
    extended = False
    question_key = None

    for k in weak:
        d = conf.dims[k]
        entry = {"dimension": k, "name": d.name, "score_before": d.score, "action": ACTIONS[k]}

        if k == "C_T" and store is not None and hasattr(store, "get_history"):
            days = rulebook.get("confidence", {}).get("extended_history_days", 90)
            history = store.get_history(profile.patient_id, since_days=days,
                                        reference_date=reference_date,
                                        exclude_date=reference_date)
            if len(history) <= len([r for r in profile.history if r.get("date") != reference_date.isoformat()]):
                history = store.get_history(profile.patient_id, exclude_date=reference_date)
            extended = True
            entry["detail"] = f"Retrieved {len(history)} readings from the database."

        if k in ("C_H", "C_X") and retriever is not None:
            terms = []
            vit = d.vitals or [f.vital for f in _of_interest(assessment)]
            for v in vit:
                terms += [v, {"sbp": "blood pressure", "dbp": "blood pressure", "hr": "heart rate",
                              "rr": "respiratory rate", "spo2": "oxygen saturation",
                              "bgl": "blood glucose"}.get(v, v)]
            terms += d.missing_context + (profile.conditions if profile else [])
            got = retriever.retrieve(" ".join(terms), k=2)
            extra += [g for g in got if g not in extra]
            entry["detail"] = f"Retrieved {len(got)} knowledge passage(s) for: {', '.join(vit) or 'context'}."

        if k in ("C_H", "C_M", "C_B") and question_key is None:
            if k == "C_H" and d.missing_context:
                question_key = d.missing_context[0]
            elif k == "C_M" and "rested" not in context and any(
                    f.vital in ("sbp", "dbp", "hr", "rr") for f in _abnormal(assessment)):
                question_key = "rested"
            elif k in ("C_M", "C_B") and "repeated" not in context:
                question_key = "repeated"
            if question_key:
                entry["question"] = CONTEXT_QUESTIONS[question_key]
        log.append(entry)

    final = compute_confidence(vitals, assessment, profile, rulebook, context=context,
                               history=history, reference_date=reference_date,
                               extended=extended)
    for e in log:
        if e["dimension"] in final.dims:
            e["score_after"] = final.dims[e["dimension"]].score
    return VerificationResult(conf, final, log, extra, question_key)


RECOMMENDATIONS = {
    "C_B": "Repeat the measurement: at least one value is right at the edge of the normal range.",
    "C_T": "Take readings regularly (ideally daily for a week) so changes can be judged against your own usual values.",
    "C_X": "The combination of readings is unusual. Repeat the measurements and mention this to your doctor.",
    "C_H": "Next time, note whether you were resting, fasting, had caffeine or had exercised before measuring.",
    "C_S": "A value is close to the urgent limit or has been getting worse. Monitor closely and contact your doctor soon.",
    "C_M": "Re-measure after sitting quietly for 5 minutes, and check the device (cuff size and position, finger probe on a warm finger).",
}
