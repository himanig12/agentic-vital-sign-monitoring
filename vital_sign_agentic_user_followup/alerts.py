"""Alert routing: every alert goes to the patient's doctor(s), whoever entered the reading.

Alert types
-----------
recheck   ABNORMAL (not severe) and the confidence layer suspects a measurement
          problem with the abnormal vital (weak C_M or C_X). One targeted
          re-measurement is requested with a deadline (default 15 min).
          * new reading normal for that vital  -> resolved automatically
          * new reading still abnormal          -> becomes 'urgent' (confirmed)
          * deadline passes without a recheck   -> becomes 'urgent'
abnormal  ABNORMAL, measurement looks reliable: doctor reviews.
urgent    SEVERE (or an escalated recheck): doctor alerted immediately.
          The patient cannot cancel it. For SEVERE readings the emergency
          contact is informed (only with the patient's consent):
          * home monitoring -> immediately
          * inpatient       -> if no doctor acknowledges within 5 minutes,
                               or when the doctor presses "Inform family"

Urgent alerts phone the doctor(s) and, when the rules above allow, the
emergency contact (notify.py). With Twilio configured these are real
automated voice calls; otherwise they are SIMULATED (logged only). Every
call attempt is stored in the alert's log.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from rules import Level

RECHECK_MINUTES = 15
DOCTOR_ACK_MINUTES = 5

_log = logging.getLogger("vital_agent.alerts")

NAMES = {"sbp": "blood pressure", "dbp": "blood pressure", "hr": "heart rate",
         "rr": "breathing rate", "spo2": "oxygen level (SpO2)", "bgl": "blood glucose"}

# Neutral re-measurement instructions shown to whoever takes the reading.
RECHECK_HOWTO = {
    "sbp": "Sit quietly for 5 minutes, back supported, arm at heart level, then measure blood pressure again.",
    "dbp": "Sit quietly for 5 minutes, back supported, arm at heart level, then measure blood pressure again.",
    "hr": "Sit quietly for 5 minutes, then measure heart rate again.",
    "rr": "Rest quietly for 5 minutes, then count breaths again for one full minute.",
    "spo2": "Warm your hands, keep the finger still, remove nail polish from that finger, then measure SpO2 again.",
    "bgl": "Wash and dry your hands, then measure blood glucose again with a fresh strip.",
}

PATIENT_MESSAGES = {
    None: "Your readings look fine. No action is needed.",
    "abnormal": "Some readings are outside your usual range. Your doctor has been informed and will review them.",
    "recheck": "Please take one more reading to confirm.",
    "urgent": "Please stay seated and rest. Your doctor has been informed.",
}


def _now():
    return datetime.now()


def _iso(t):
    return t.isoformat(timespec="seconds")


def _parse(s):
    return datetime.fromisoformat(s) if s else None


def send_message(to_name, phone, text) -> str:
    """Phone call (real if Twilio is configured, else simulated). Returns a log line."""
    from notify import call
    return call(to_name, phone, text)


# --------------------------------------------------------------- decision
def suspected_vitals(result) -> list[str]:
    """Abnormal vitals that the confidence layer thinks may be a measurement problem."""
    conf = result.confidence.final if result.confidence else None
    if conf is None:
        return []
    abnormal = [f.vital for f in result.assessment.findings if f.level == Level.ABNORMAL]
    sus = []
    for key in ("C_M", "C_X"):
        d = conf.dims.get(key)
        if d is not None and d.score < conf.threshold:
            sus += [v for v in d.vitals if v in abnormal and v not in sus]
    return sus


def classify(result) -> tuple[str | None, str]:
    """Return (alert type or None, vital to recheck)."""
    a = result.assessment
    if not a.findings:
        return None, ""
    if a.level == Level.SEVERE:
        return "urgent", ""
    if a.level == Level.ABNORMAL:
        sus = suspected_vitals(result)
        return ("recheck", sus[0]) if sus else ("abnormal", "")
    return None, ""


def _doctor_text(result, atype, vital):
    a = result.assessment
    bad = [f for f in a.findings if f.level >= Level.ABNORMAL]
    vals = "; ".join(f"{f.vital.upper()} {f.value:g}" for f in bad) or "no abnormal values"
    if atype == "urgent":
        txt = f"SEVERE reading: {vals}."
        if a.combination_reasons:
            txt += " Combination rule fired."
    elif atype == "recheck":
        d = result.confidence.final
        why = " ".join(d.dims["C_M"].reasons + d.dims["C_X"].reasons)
        txt = f"Recheck requested for {vital.upper()} ({vals}). Possible measurement issue: {why}"
    else:
        txt = f"Abnormal reading: {vals}."
    return txt


# ------------------------------------------------------------------ route
def route(store, result, patient_id, entered_by="patient", existing_alert_id=None, now=None) -> dict:
    """Create/update alerts for a finished or first-pass pipeline result.

    Returns {"alert_id", "type", "patient_message", "howto", "family_notified"}.
    `existing_alert_id`: alert created by the first pass of the same reading
    (follow-up question), so the second pass updates it instead of duplicating.
    """
    now = now or _now()
    pid = patient_id
    out = {"alert_id": existing_alert_id, "type": None, "patient_message": PATIENT_MESSAGES[None],
           "howto": "", "family_notified": False}
    if pid is None or not result.assessment.findings:
        return out

    # 1) A new reading answers an open recheck for this patient.
    confirmed_id = None
    for al in store.open_alerts([pid], types=["recheck"]):
        if al["alert_id"] == existing_alert_id:
            continue
        f = next((x for x in result.assessment.findings if x.vital == al["vital"]), None)
        if f is None:
            continue
        if f.level == Level.NORMAL:
            store.update_alert(al["alert_id"], status="resolved", resolved_at=_iso(now),
                               resolved_by="system",
                               resolution=f"Recheck normal: {f.vital.upper()} {f.value:g}.")
        else:
            store.update_alert(al["alert_id"], type="urgent",
                               message=al["message"] + f" | Recheck CONFIRMED: {f.vital.upper()} {f.value:g}.",
                               deadline=_iso(now + timedelta(minutes=DOCTOR_ACK_MINUTES)))
            _notify_doctors(store, al["alert_id"], pid, "Recheck confirmed the abnormal value.")
            confirmed_id = al["alert_id"]

    # 2) Alert for this reading itself.
    atype, vital = classify(result)
    severe = int(result.assessment.level == Level.SEVERE)
    if confirmed_id and not severe:
        # The recheck confirmed the value: that alert (now urgent) covers this reading.
        if existing_alert_id and existing_alert_id != confirmed_id:
            store.update_alert(existing_alert_id, status="resolved", resolved_at=_iso(now),
                               resolved_by="system", resolution=f"Merged into alert {confirmed_id}.")
        out.update(alert_id=confirmed_id, type="urgent", patient_message=PATIENT_MESSAGES["urgent"])
        return out
    if atype is None:
        if existing_alert_id:
            store.update_alert(existing_alert_id, status="resolved", resolved_at=_iso(now),
                               resolved_by="system", resolution="Reassessed as normal.")
        out["alert_id"] = None
        return out

    deadline = now + timedelta(minutes=RECHECK_MINUTES if atype == "recheck" else DOCTOR_ACK_MINUTES)
    fields = dict(type=atype, severe=severe, vital=vital, message=_doctor_text(result, atype, vital),
                  deadline=_iso(deadline) if atype in ("recheck", "urgent") else None)
    if existing_alert_id and store.get_alert(existing_alert_id):
        store.update_alert(existing_alert_id, **fields)
        alert_id = existing_alert_id
    else:
        alert_id = store.create_alert(patient_id=pid, reading_date=result.reading_date.isoformat(),
                                      entered_by=entered_by, **fields)
        if atype == "urgent":
            _notify_doctors(store, alert_id, pid, "SEVERE vital-sign reading.")

    out.update(alert_id=alert_id, type=atype, patient_message=PATIENT_MESSAGES[atype],
               howto=RECHECK_HOWTO.get(vital, "") if atype == "recheck" else "")

    # Home monitoring: family informed immediately for SEVERE (with consent).
    if severe and store.patient_settings(pid).get("care_setting") == "home":
        out["family_notified"] = inform_family(store, alert_id, reason="home monitoring, severe reading")
    return out


def _notify_doctors(store, alert_id, pid, text):
    for d in store.doctors_for_patient(pid):
        store.append_alert_log(alert_id, send_message(d["display_name"] or d["username"], d["phone"],
                                                      f"Vital sign alert. Patient {pid}. {text} Please open the dashboard."))


def inform_family(store, alert_id, reason="doctor request") -> bool:
    al = store.get_alert(alert_id)
    if al is None or al["family_notified"]:
        return bool(al and al["family_notified"])
    pid = al["patient_id"]
    if not store.patient_settings(pid).get("family_consent"):
        store.append_alert_log(alert_id, "Family NOT informed: no consent on file.")
        return False
    ec = store.get(pid).emergency_contact or {}
    if not ec.get("phone"):
        store.append_alert_log(alert_id, "Family NOT informed: no emergency contact number.")
        return False
    msg = send_message(ec.get("name", "Emergency contact"), ec.get("phone"),
                       f"This is an automated message from the hospital vital sign monitoring system. "
                       f"Patient {store.get(pid).name or pid} had an urgent vital sign reading. "
                       f"The care team has been alerted. Please contact the hospital.")
    store.update_alert(alert_id, family_notified=1)
    store.append_alert_log(alert_id, f"{msg}  ({reason})")
    return True


# ------------------------------------------------------------- escalation
def check_escalations(store, now=None) -> list[str]:
    """Run deadlines. Call regularly (doctor dashboard refresh / escalation_worker.py)."""
    now = now or _now()
    done = []
    for al in store.open_alerts():
        dl = _parse(al["deadline"])
        if dl is None or now < dl:
            continue
        if al["type"] == "recheck" and al["status"] == "open":
            store.update_alert(al["alert_id"], type="urgent",
                               message=al["message"] + " | Recheck NOT done by the deadline.",
                               deadline=_iso(now + timedelta(minutes=DOCTOR_ACK_MINUTES)))
            _notify_doctors(store, al["alert_id"], al["patient_id"], "Recheck not done in time.")
            done.append(f"alert {al['alert_id']}: recheck overdue -> urgent")
        elif al["type"] == "urgent" and al["status"] == "open" and al["severe"] and not al["family_notified"]:
            if inform_family(store, al["alert_id"], reason=f"no doctor acknowledgement in {DOCTOR_ACK_MINUTES} min"):
                done.append(f"alert {al['alert_id']}: family informed")
    return done


# ---------------------------------------------------------- doctor actions
def acknowledge(store, alert_id, doctor):
    store.update_alert(alert_id, status="acknowledged", acknowledged_at=_iso(_now()), acknowledged_by=doctor)


def resolve(store, alert_id, doctor, note=""):
    store.update_alert(alert_id, status="resolved", resolved_at=_iso(_now()), resolved_by=doctor,
                       resolution=note or "Resolved by doctor.")


def patient_note(store, alert_id, note):
    al = store.get_alert(alert_id)
    if al:
        sep = " | " if al["patient_note"] else ""
        store.update_alert(alert_id, patient_note=al["patient_note"] + sep + note)


def time_left(al, now=None) -> str:
    dl = _parse(al.get("deadline"))
    if dl is None:
        return ""
    s = int((dl - (now or _now())).total_seconds())
    if s <= 0:
        return "overdue"
    return f"{s // 60}:{s % 60:02d} left"
