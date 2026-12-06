"""End-to-end pipeline (matches the architecture diagram).

PATIENT VITALS + HISTORY (database)
  -> Data processing & validation        (rules.assess: plausibility, missing)
  -> RAG knowledge retrieval              (KeywordRetriever)
  -> Rule-based clinical engine           (rules.assess: NORMAL/ABNORMAL/SEVERE)
  -> Multi-dimension confidence           (confidence.compute_confidence)
  -> Confidence analysis                  sufficient? / weak dimension?
       weak -> targeted retrieval / structured verification -> recalculate
  -> Structured final clinical assessment (build_final_assessment)
  -> Constrained LLM explanation          (agents.*, report.explain)
  -> Patient-facing report                (report.py)
"""
from dataclasses import dataclass, field
from datetime import date

from agents import ROUTES, AgentOutput, followup_agent
from confidence import (CONTEXT_QUESTIONS, RECOMMENDATIONS, VerificationResult,
                        compute_confidence, normalise_context, verify, _yn)
from rules import Assessment, Level, assess


@dataclass
class Result:
    assessment: Assessment
    output: object
    retrieved: list[str] = field(default_factory=list)
    followup_question: str = ""
    followup_key: str | None = None
    confidence: VerificationResult | None = None
    final: dict | None = None
    context: dict = field(default_factory=dict)
    reading_date: date | None = None
    vitals: dict = field(default_factory=dict)


def _query(assessment, profile):
    terms = []
    for f in assessment.findings:
        if f.level >= Level.ABNORMAL or f.personalized:
            terms.append(f.vital)
            terms.append(f.direction)
    terms += profile.conditions
    return " ".join(x for x in terms if x)


def _merge_context(context, answers):
    ctx = dict(context or {})
    if answers and answers.get("followup_key") and answers.get("followup"):
        y = _yn(answers["followup"])
        if y:
            ctx[answers["followup_key"]] = y
    return normalise_context(ctx)


def recommendations(level, conf_final):
    if level == Level.SEVERE:
        recs = ["Seek urgent medical assessment now (go to the emergency department or call emergency services).",
                "Do not wait for a repeat reading before getting help."]
        if "C_M" in conf_final.weak:
            recs.append("If it does not delay care, repeat the reading once; tell the clinician both values.")
        recs.append("Keep taking your medicines as prescribed and bring the list with you.")
        return recs
    if level == Level.ABNORMAL:
        recs = ["Rest quietly for 5 minutes and repeat the measurement.",
                "If the value stays outside the expected range on repeat readings, or you develop symptoms, "
                "contact your doctor.",
                "Keep taking your medicines as prescribed; do not change them without your doctor."]
    else:
        recs = ["No action needed beyond your usual monitoring."]
    recs += [RECOMMENDATIONS[k] for k in conf_final.weak if k in RECOMMENDATIONS]
    return recs


def build_final_assessment(profile, vitals, assessment, ver, context, rulebook,
                           output=None, answers=None, question=None, reading_date=None):
    findings = []
    for f in assessment.findings:
        rule = rulebook["vitals"][f.vital]
        findings.append({
            "vital": f.vital, "value": f.value, "unit": rule.get("unit", ""),
            "normal": rule["normal"], "severe_low": rule.get("severe_low"),
            "severe_high": rule.get("severe_high"),
            "baseline": round(profile.baseline[f.vital], 1) if f.vital in profile.baseline else None,
            "level": f.level.name, "direction": f.direction, "personalized": f.personalized,
            "reason": f.reason,
        })
    return {
        "patient": {"id": profile.patient_id, "name": profile.name, "age": profile.age,
                    "sex": profile.sex, "conditions": profile.conditions,
                    "medications": profile.medications},
        "reading_date": (reading_date or date.today()).isoformat(),
        "level": assessment.level.name,
        "findings": findings,
        "combination_reasons": assessment.combination_reasons,
        "missing": assessment.missing,
        "invalid": [list(x) for x in assessment.invalid],
        "context": context,
        "followup": ({"question": question, "answer": (answers or {}).get("followup", "")}
                     if question else None),
        "confidence": ver.to_dict() if ver else None,
        "recommendations": recommendations(assessment.level, ver.final) if ver else [],
        "agent": getattr(output, "agent", None),
        "agent_message": getattr(output, "message", None),
        "rulebook_version": assessment.rulebook_version,
    }


def run(patient_id, vitals, *, store, retriever, llm, rulebook, answers=None,
        context=None, reading_date=None):
    today = reading_date or date.today()
    is_db = hasattr(store, "get_history")

    # Baseline is built from history BEFORE today's reading (no self-influence).
    if is_db:
        profile = store.get(patient_id, rulebook=rulebook, exclude_date=today)
    else:
        if store.get(patient_id) is None:
            return Result(Assessment(), None)
        store.refresh_baseline(patient_id, rulebook, reference_date=today, exclude_date=today)
        profile = store.get(patient_id)
    if profile is None:
        return Result(Assessment(), None)

    # Validation + rule engine
    assessment = assess(vitals, rulebook, profile.baseline, profile.baseline_range)
    # RAG
    retrieved = retriever.retrieve(_query(assessment, profile), k=3)

    # Multi-dimension confidence + analysis/verification loop
    ctx = _merge_context(context, answers)
    conf = compute_confidence(vitals, assessment, profile, rulebook, context=ctx,
                              reference_date=today)
    ver = verify(conf, vitals=vitals, assessment=assessment, profile=profile,
                 rulebook=rulebook, context=ctx, store=store if is_db else None,
                 retriever=retriever, reference_date=today)
    retrieved += [x for x in ver.extra_retrieved if x not in retrieved]

    # Store the reading (same-day re-analysis replaces the row)
    if is_db:
        store.record_vitals(patient_id, vitals, rulebook, record_date=today, context=ctx)
    else:
        store.record_vitals(patient_id, vitals, rulebook, record_date=today)

    common = dict(confidence=ver, context=ctx, reading_date=today, vitals=dict(vitals))

    if not assessment.findings:
        out = AgentOutput("needs_info", "Please re-measure the supplied vital signs.")
        return Result(assessment, out, retrieved, **common)

    # Severe findings bypass follow-up questions.
    if assessment.level == Level.SEVERE:
        output = ROUTES[Level.SEVERE](profile, assessment, retrieved, llm, answers, confidence=ver.final)
        return _finish(store, is_db, profile, vitals, assessment, ver, ctx, rulebook,
                       output, answers, retrieved, today)

    # First pass on an ABNORMAL reading: ask ONE question, targeted at the
    # weakest confidence dimension when possible.
    if assessment.level == Level.ABNORMAL and answers is None:
        if ver.question_key:
            q, key = CONTEXT_QUESTIONS[ver.question_key], ver.question_key
        else:
            q, key = followup_agent(profile, assessment, retrieved, {}, llm), None
        return Result(assessment, None, retrieved, followup_question=q, followup_key=key, **common)

    output = ROUTES[assessment.level](profile, assessment, retrieved, llm, answers, confidence=ver.final)
    return _finish(store, is_db, profile, vitals, assessment, ver, ctx, rulebook,
                   output, answers, retrieved, today)


def _finish(store, is_db, profile, vitals, assessment, ver, ctx, rulebook, output,
            answers, retrieved, today):
    question = None
    if answers and answers.get("followup_key"):
        question = CONTEXT_QUESTIONS.get(answers["followup_key"])
    elif answers and answers.get("question"):
        question = answers["question"]
    final = build_final_assessment(profile, vitals, assessment, ver, ctx, rulebook,
                                   output, answers, question, today)
    if is_db:
        store.save_assessment(profile.patient_id, today, assessment.level.name,
                              ver.to_dict(), final)
    return Result(assessment, output, retrieved, confidence=ver, final=final,
                  context=ctx, reading_date=today, vitals=dict(vitals))
