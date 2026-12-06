
"""Agents for the vital-sign prototype.

Severity is determined by the deterministic rule engine.
The follow-up agent uses retrieved medical-knowledge context to identify
decision-relevant missing information. It cannot override severe rules.
"""
import logging
import time
from dataclasses import dataclass, field
from rules import Level

GUARDRAILS = """You are a health-information assistant for a research prototype.
The deterministic rule engine determines severity. Never change that severity,
invent patient facts, diagnose, or prescribe/change medication.
Use only supplied patient data and retrieved reference context.
If evidence confidence is Low or Moderate, say plainly what is uncertain and why,
but never use uncertainty to downplay a SEVERE or ABNORMAL result."""

_logger = logging.getLogger("vital_agent.dispatch")
if not _logger.handlers:
    logging.basicConfig(level=logging.INFO)

@dataclass
class EmergencyAlert:
    patient_id: str
    contact: dict = field(default_factory=dict)
    pending: bool = True
    dispatched: bool = False
    dispatch_message: str = ""
    cancel_window_s: int = 30
    created_at: float = field(default_factory=time.time)

    def cancel(self):
        self.pending = False

    def seconds_remaining(self) -> float:
        return max(0.0, self.cancel_window_s - (time.time() - self.created_at))

def dispatch_alert(alert: EmergencyAlert) -> str:
    """Fires once the cancel window elapses without a cancel.

    This is a SIMULATED send (logged, not actually delivered) so the prototype
    demonstrates the trigger logic without needing a paid WhatsApp/SMS provider.
    Swap the body of this function for a real Twilio (or similar) call later --
    everything that decides WHEN to call it stays the same.
    """
    name = alert.contact.get("name", "emergency contact")
    phone = alert.contact.get("phone", "no number on file")
    message = (f"[SIMULATED WHATSAPP] To {name} ({phone}): patient {alert.patient_id} "
               f"has a SEVERE vital-sign reading and was not cancelled within "
               f"{alert.cancel_window_s}s. Please check on them.")
    _logger.info(message)
    alert.dispatched = True
    alert.dispatch_message = message
    return message

@dataclass
class AgentOutput:
    agent: str
    message: str
    alert: EmergencyAlert | None = None

def _llm(llm, prompt, fallback):
    try:
        out = (llm(prompt) or "").strip()
        return out or fallback
    except Exception:
        return fallback

def facts(profile, assessment, retrieved, answers=None, confidence=None):
    s = ["CURRENT RULE-ENGINE FINDINGS:"]
    for f in assessment.findings:
        s.append(f"- {f.reason} -> {f.level.name}" +
                 (" | PERSONALIZED BASELINE" if f.personalized else ""))
    s.append(f"OVERALL LEVEL: {assessment.level.name}")
    if profile:
        s.append(f"PATIENT: {profile.patient_id}, age={profile.age}, sex={profile.sex}")
        s.append(f"CONDITIONS: {profile.conditions or ['none recorded']}")
        s.append(f"MEDICATIONS: {profile.medications or ['none recorded']}")
        s.append(f"WEEKLY PERSONALIZED BASELINE AVERAGES: {profile.baseline}")
        s.append(f"RECENT HISTORY: {profile.history[-3:]}")
    if retrieved:
        s.append("RETRIEVED MEDICAL KNOWLEDGE:")
        s.extend("- "+x.replace("\n"," ") for x in retrieved)
    if answers:
        s.append("FOLLOW-UP ANSWERS:")
        s.extend(f"- {k}: {v}" for k,v in answers.items() if k != "followup_key")
    if confidence is not None:
        s.append(f"EVIDENCE CONFIDENCE: {confidence.label()} (weakest dimension score "
                 f"{confidence.overall:.2f})")
        for k in confidence.weak:
            d = confidence.dims[k]
            s.append(f"- weak {k} {d.name}: " + " ".join(d.reasons))
    return "\n".join(s)

def followup_agent(profile, assessment, retrieved, answers, llm):
    prompt = f"""{GUARDRAILS}

{facts(profile, assessment, retrieved, answers)}

You are the Follow-up Question Agent.
Determine whether one additional piece of information could materially change
the interpretation or immediate advice. Use the retrieved medical knowledge
to select the question. Ask ONLY ONE concise question.
Do not ask for information that is already available.
Return exactly the question, without an answer or explanation."""
    fallback = ""
    if assessment.level == Level.ABNORMAL:
        fallback = "Was this measurement taken after resting quietly for at least 5 minutes?"
    return _llm(llm, prompt, fallback)

def normal_agent(profile, assessment, retrieved, llm, answers=None, confidence=None):
    prompt = f"""{GUARDRAILS}

{facts(profile, assessment, retrieved, answers, confidence)}

Give a concise interpretation. If a reading is outside a general range but close to this patient's weekly
baseline average, explicitly describe that personalized context without
calling it medically normal solely because it matches the baseline."""
    fallback = "The current readings do not trigger an abnormal or severe rule."
    return AgentOutput("agent1_normal", _llm(llm,prompt,fallback))

def abnormal_agent(profile, assessment, retrieved, llm, answers=None, confidence=None):
    prompt = f"""{GUARDRAILS}

{facts(profile, assessment, retrieved, answers, confidence)}

Explain the abnormal finding, suggest low-risk precautions and rechecking,
and state when timely medical attention is appropriate. Do not change medication."""
    fallback = "Some readings are outside the expected range. Rest and recheck as appropriate, and seek medical advice if the abnormality persists or symptoms develop."
    return AgentOutput("agent2_abnormal", _llm(llm,prompt,fallback))

def emergency_agent(profile, assessment, retrieved, llm, answers=None, confidence=None):
    prompt = f"""{GUARDRAILS}

{facts(profile, assessment, [], answers, confidence)}

The rule engine has classified this as severe. Write a brief urgent message
recommending urgent medical assessment. Do not diagnose and do not claim that
an emergency call has actually been placed."""
    fallback = "The current readings meet the prototype's severe-alert criteria. Please seek urgent medical assessment."
    return AgentOutput("agent3_emergency",
                       _llm(llm,prompt,fallback),
                       EmergencyAlert(
                           profile.patient_id if profile else "unknown",
                           contact=(profile.emergency_contact if profile else {}),
                       ))

ROUTES = {
    Level.NORMAL: normal_agent,
    Level.ABNORMAL: abnormal_agent,
    Level.SEVERE: emergency_agent
}
