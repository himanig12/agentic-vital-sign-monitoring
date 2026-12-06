import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import alerts as A
from notify import calls_enabled
from database import PatientDB
from history import KeywordRetriever, NullRetriever
from pipeline import run
from report import generate_report
from rules import load_rulebook

HERE = os.path.dirname(__file__)
st.set_page_config(page_title="Agentic Vital-Sign Interpreter", page_icon="🩺", layout="wide")


@st.cache_resource
def load_system():
    rules = load_rulebook(os.path.join(HERE, "rulebook.json"))
    # SQLite database. Created from patients.json on first run (synthetic
    # history shifted so the newest reading is yesterday -- see README).
    store = PatientDB(os.path.join(HERE, "vitals.db"),
                      seed_json=os.path.join(HERE, "patients.json"), rulebook=rules,
                      shift_to=date.today() - timedelta(days=1))
    kp = os.path.join(HERE, "medical_knowledge.txt")
    retriever = KeywordRetriever.from_file(kp) if os.path.exists(kp) else NullRetriever()
    store.initialize_baselines(rules)
    return store, rules, retriever


store, rules, retriever = load_system()
CALLS_ON = calls_enabled()

for k, v in {"user": None, "answers": {}, "result": None, "chat": [], "last_patient": None,
             "pending_vitals": None, "pending_context": {}, "report": None,
             "alert_out": None, "goto_pid": None, "note_sent": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_case():
    for k, v in {"answers": {}, "result": None, "chat": [], "pending_vitals": None,
                 "pending_context": {}, "report": None, "alert_out": None, "note_sent": False}.items():
        st.session_state[k] = v


# =================================================================== login
def login_screen():
    st.title("Agentic AI for Personalized Vital-Sign Interpretation")
    st.caption("Synthetic research prototype | Sign in as a doctor or a patient")
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            user = store.verify_user(u, p)
            if user:
                st.session_state.user = user
                reset_case()
                st.rerun()
            else:
                st.error("Wrong username or password.")
    with st.expander("Demo accounts (synthetic data only)"):
        st.markdown("- **Doctors:** `doctor1` (all patients), `doctor2` (P016–P030) · password `doctor123`\n"
                    "- **Patients:** `p001` … `p030` · password `patient123`\n"
                    "- P026–P030 are set to *home monitoring*; the others are *inpatients*.")


if st.session_state.user is None:
    login_screen()
    st.stop()

user = st.session_state.user
is_doctor = user["role"] == "doctor"


# ================================================================= helpers
def get_llm(use_ollama):
    if use_ollama:
        try:
            from llm import ollama_llm
            return ollama_llm
        except Exception:
            pass
    return lambda prompt: ""


def vitals_form():
    st.header("New reading")
    v = {
        "sbp": st.number_input("Systolic BP", 20.0, 300.0, 120.0),
        "dbp": st.number_input("Diastolic BP", 20.0, 200.0, 80.0),
        "hr": st.number_input("Heart Rate", 15.0, 250.0, 72.0),
        "rr": st.number_input("Respiratory Rate", 4.0, 60.0, 15.0),
        "spo2": st.number_input("SpO₂ (%)", 50.0, 100.0, 98.0),
        "bgl": st.number_input("Blood Glucose", 20.0, 900.0, 95.0),
    }
    st.caption("Measurement context (improves confidence)")
    opts = ["Unknown", "Yes", "No"]
    ctx_in = {
        "rested": st.selectbox("Rested 5 min before measuring?", opts),
        "fasting": st.selectbox("Fasting (no food 8 h)?", opts),
        "caffeine": st.selectbox("Caffeine in last 30 min?", opts),
        "exercise": st.selectbox("Exercise in last 30 min?", opts),
        "symptoms": st.selectbox("Breathless / chest pain / dizzy?", opts),
    }
    ctx = {k: x.lower() for k, x in ctx_in.items() if x != "Unknown"}
    use_ollama = st.checkbox("Use Qwen3:8B via Ollama")
    go = st.button("Analyze", type="primary", use_container_width=True)
    return v, ctx, use_ollama, go


def analyze(pid, vitals, ctx, answers, use_ollama):
    """Run the pipeline and route the alert to the doctor(s)."""
    result = run(pid, vitals, store=store, retriever=retriever, llm=get_llm(use_ollama),
                 rulebook=rules, answers=answers, context=ctx)
    prev = st.session_state.alert_out
    out = A.route(store, result, pid, entered_by=user["role"],
                  existing_alert_id=prev["alert_id"] if prev else None)
    st.session_state.result = result
    st.session_state.alert_out = out


def followup_block(pid, use_ollama):
    """One follow-up question before finalizing an ABNORMAL reading."""
    result = st.session_state.result
    st.subheader("One question before finishing")
    st.warning(result.followup_question)
    if result.followup_key:
        ans = st.radio("Your answer", ["Yes", "No"], horizontal=True, key="followup_answer")
    else:
        ans = st.text_input("Your answer", key="followup_answer")
    c1, c2 = st.columns(2)
    if c1.button("Submit answer", type="primary"):
        st.session_state.answers = {"followup": ans, "followup_key": result.followup_key,
                                    "question": result.followup_question}
        analyze(pid, st.session_state.pending_vitals, st.session_state.pending_context,
                st.session_state.answers, use_ollama)
        st.rerun()
    if c2.button("Skip"):
        st.session_state.answers = {}
        analyze(pid, st.session_state.pending_vitals, st.session_state.pending_context, {}, use_ollama)
        st.rerun()


def history_table(p):
    rows = [{"Date": r["date"], "BP": f"{r['vitals'].get('sbp', ''):g}/{r['vitals'].get('dbp', ''):g}"
             if "sbp" in r["vitals"] and "dbp" in r["vitals"] else "",
             "HR": r["vitals"].get("hr"), "RR": r["vitals"].get("rr"), "SpO₂": r["vitals"].get("spo2"),
             "Glucose": r["vitals"].get("bgl"), "Status": (r.get("severity") or "").title()}
            for r in reversed(p.history)]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("No readings stored yet.")


def report_block(result, use_ollama):
    if result is None or result.final is None:
        return
    st.subheader("Report")
    if st.button("Generate report", type="primary"):
        st.session_state.report = generate_report(store, result, get_llm(use_ollama) if use_ollama else None)
    rep = st.session_state.report
    if rep:
        c1, c2 = st.columns(2)
        c1.download_button("Download PDF", rep["pdf"], file_name=f"{rep['report_id']}.pdf",
                           mime="application/pdf", use_container_width=True)
        c2.download_button("Download HTML", rep["html"], file_name=f"{rep['report_id']}.html",
                           mime="text/html", use_container_width=True)
        components.html(rep["html"], height=900, scrolling=True)


def saved_reports(pid):
    past = store.list_reports(pid)
    if past:
        with st.expander(f"Saved reports ({len(past)})"):
            for r in past:
                st.download_button(f"{r['created_at']} · {r['level']} · {r['report_id']}",
                                   store.get_report_html(r["report_id"]), file_name=f"{r['report_id']}.html",
                                   mime="text/html", key=f"dl_{r['report_id']}")


def question_block(p, use_ollama):
    st.subheader("Ask a question about the readings")
    q = st.text_input("Your question", placeholder="e.g., Why is my BP considered usual for me?",
                      key="user_question")
    if st.button("Ask") and q.strip():
        context = retriever.retrieve(q + " " + " ".join(p.conditions), k=4)
        history_text = "\n".join(f"{x['date']}: {x['vitals']}" for x in p.history[-10:])
        prompt = f"""You are a health-information assistant for a research prototype.
Answer using ONLY the patient data, history and retrieved knowledge below.
Do not diagnose. Do not prescribe or change medication. If the answer is not in the context, say so.

PATIENT: age {p.age}, sex {p.sex}, conditions {p.conditions}, medications {p.medications}
PERSONAL BASELINE: {p.baseline}
HISTORY:
{history_text}
RETRIEVED KNOWLEDGE:
{context}

QUESTION: {q}"""
        ans = get_llm(use_ollama)(prompt) or "I could not generate an answer. Please check that Ollama is running."
        st.session_state.chat += [("You", q), ("Assistant", ans)]
        st.rerun()
    for role, msg in st.session_state.chat:
        st.markdown(f"**{role}:** {msg}")


# ============================================================ patient view
def patient_view():
    pid = user["patient_id"]
    p = store.get(pid)
    with st.sidebar:
        st.markdown(f"**{user['display_name'] or pid}** · patient")
        if st.button("Sign out"):
            st.session_state.user = None
            st.rerun()
        st.divider()
        vitals, ctx, use_ollama, go = vitals_form()

    st.title("My vital signs")
    st.caption(f"{p.name} · {pid}")

    if go:
        reset_case()
        st.session_state.pending_vitals, st.session_state.pending_context = vitals, ctx
        analyze(pid, vitals, ctx, None, use_ollama)
        st.rerun()

    # A recheck requested earlier and still waiting.
    for al in store.open_alerts([pid], types=["recheck"]):
        if not st.session_state.alert_out or st.session_state.alert_out.get("alert_id") != al["alert_id"]:
            st.info(f"Your care team would like one more {A.NAMES.get(al['vital'], 'reading')} reading. "
                    + A.RECHECK_HOWTO.get(al["vital"], ""))

    result, out = st.session_state.result, st.session_state.alert_out
    if result is not None:
        st.divider()
        if result.output is None and result.followup_question:
            followup_block(pid, use_ollama)
        elif out:
            t = out["type"]
            if t is None:
                st.success(out["patient_message"])
            elif t == "recheck":
                st.info(f"**{out['patient_message']}** {out['howto']} "
                        f"Then enter the new values on the left and press Analyze.")
            elif t == "abnormal":
                st.info(out["patient_message"])
            else:  # urgent
                st.warning(f"**{out['patient_message']}** If you feel very unwell, call emergency "
                           f"services (112) or ask the nearest staff member for help.")
                if out.get("family_notified"):
                    st.caption("Your emergency contact is being called." if CALLS_ON
                               else "Your emergency contact has also been informed (simulated call in this prototype).")
                if out.get("alert_id") and not st.session_state.note_sent:
                    if st.button("I entered a wrong value"):
                        A.patient_note(store, out["alert_id"], "Patient says a value was entered wrongly.")
                        st.session_state.note_sent = True
                        st.rerun()
                if st.session_state.note_sent:
                    st.caption("Thank you. Your doctor will see this note. Please enter the correct values.")
            report_block(result, use_ollama)

    st.divider()
    st.subheader("My readings")
    history_table(store.get(pid))
    saved_reports(pid)
    st.divider()
    question_block(p, use_ollama)


# ============================================================= doctor view
BADGE = {"urgent": "🔴 URGENT", "recheck": "🟡 RECHECK", "abnormal": "🟠 REVIEW"}


def _goto(pid):
    st.session_state.goto_pid = pid


@st.fragment(run_every=5)
def alert_inbox(my_patients):
    """Doctor's alert inbox. Refreshes every 5 s and runs the deadlines.
    Buttons use callbacks, so the list is redrawn with the new state at once."""
    if st.session_state.goto_pid:
        st.rerun()  # "Open" was pressed: rerun the whole page to show that patient
    A.check_escalations(store)
    items = store.open_alerts(my_patients)
    st.subheader(f"Alert inbox ({len(items)})")
    if not items:
        st.success("No open alerts for your patients.")
        return
    for al in items:
        with st.container(border=True):
            c1, c2 = st.columns([5, 3])
            left = A.time_left(al)
            status = "acknowledged" if al["status"] == "acknowledged" else "open"
            c1.markdown(f"**{BADGE.get(al['type'], al['type'])} · {al['patient_id']}** · {status} · "
                        f"entered by {al['entered_by'] or '—'} · {al['created_at'][11:16]}"
                        + (f" · **{left}**" if left else ""))
            c1.write(al["message"])
            if al["patient_note"]:
                c1.warning(f"Patient note: {al['patient_note']}")
            if al["family_notified"]:
                c1.caption("Emergency contact called." if CALLS_ON else "Emergency contact informed (simulated call).")
            b1, b2, b3, b4 = c2.columns(4)
            aid = al["alert_id"]
            if al["status"] == "open":
                b1.button("Ack", key=f"ack{aid}", on_click=A.acknowledge, args=(store, aid, user["username"]))
            if not al["family_notified"]:
                b2.button("Family", key=f"fam{aid}", help="Inform the emergency contact",
                          on_click=A.inform_family, args=(store, aid, f"requested by {user['username']}"))
            b3.button("Resolve", key=f"res{aid}", on_click=A.resolve, args=(store, aid, user["username"]))
            b4.button("Open", key=f"open{aid}", on_click=_goto, args=(al["patient_id"],))
            if al["log"]:
                with c2.expander("Calls made"):
                    st.text(al["log"])


def register_patient_form():
    with st.expander("Register new patient"):
        with st.form("new_patient", clear_on_submit=True):
            n_name = st.text_input("Name")
            n_age = st.number_input("Age", 0, 120, 40)
            n_sex = st.selectbox("Sex", ["female", "male", "other"])
            n_cond = st.text_input("Previous problems / conditions (comma separated)")
            n_meds = st.text_input("Medications (comma separated)")
            n_ec_name = st.text_input("Emergency contact name")
            n_ec_phone = st.text_input("Emergency contact phone")
            n_setting = st.selectbox("Care setting", ["inpatient", "home"])
            n_consent = st.checkbox("Patient agrees that the emergency contact may be informed")
            n_pw = st.text_input("Patient login password", type="password")
            if st.form_submit_button("Save to database"):
                if len(n_pw) < 6:
                    st.error("Choose a password of at least 6 characters for the patient login.")
                else:
                    new_id = store.next_patient_id()
                    store.add_patient(new_id, name=n_name, age=int(n_age), sex=n_sex,
                                      conditions=[x.strip() for x in n_cond.split(",") if x.strip()],
                                      medications=[x.strip() for x in n_meds.split(",") if x.strip()],
                                      emergency_contact={"name": n_ec_name, "phone": n_ec_phone},
                                      care_setting=n_setting, family_consent=n_consent)
                    store.create_user(new_id.lower(), n_pw, "patient", patient_id=new_id, display_name=n_name)
                    store.assign_patient(user["username"], new_id)
                    st.success(f"Saved as {new_id}. Patient login: {new_id.lower()}")


def doctor_view():
    my_patients = store.patients_for_doctor(user["username"])
    if st.session_state.goto_pid in my_patients:
        st.session_state.doctor_pid = st.session_state.goto_pid
    st.session_state.goto_pid = None

    with st.sidebar:
        st.markdown(f"**{user['display_name'] or user['username']}** · doctor")
        if st.button("Sign out"):
            st.session_state.user = None
            st.rerun()
        st.divider()
        if not my_patients:
            st.warning("No patients are assigned to you yet.")
        pid = st.selectbox("Select patient", my_patients, key="doctor_pid") if my_patients else None
        register_patient_form()
        st.divider()
        vitals, ctx, use_ollama, go = vitals_form()

    st.title("Doctor dashboard")
    alert_inbox(my_patients)
    if pid is None:
        return
    if pid != st.session_state.last_patient:
        reset_case()
        st.session_state.last_patient = pid

    p = store.get(pid)
    st.divider()
    st.header(f"{p.name} · {pid}")
    s = store.patient_settings(pid)
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Age / sex:** {p.age} / {p.sex}")
    c1.write("**Previous problems:** " + (", ".join(p.conditions) or "None"))
    c1.write("**Medications:** " + (", ".join(p.medications) or "None"))
    ec = p.emergency_contact or {}
    c2.write(f"**Emergency contact:** {ec.get('name', '—')} {ec.get('phone', '')}")
    new_setting = c3.selectbox("Care setting", ["inpatient", "home"],
                               index=0 if s.get("care_setting") != "home" else 1, key=f"cs_{pid}")
    new_consent = c3.checkbox("Consent to inform family", value=s.get("family_consent", False), key=f"fc_{pid}")
    if new_setting != s.get("care_setting") or new_consent != s.get("family_consent"):
        store.set_patient_settings(pid, new_setting, new_consent)
        st.toast("Patient settings saved.")

    if go:
        reset_case()
        st.session_state.pending_vitals, st.session_state.pending_context = vitals, ctx
        analyze(pid, vitals, ctx, None, use_ollama)
        st.rerun()

    with st.expander("Reading history", expanded=False):
        history_table(p)
    with st.expander("Personalized baseline"):
        st.caption("Rolling average of the latest 7 recorded days. A day with a severe reading is excluded.")
        for vital, avg in p.baseline.items():
            st.write(f"**{vital.upper()}**: {avg:.2f}")

    result, out = st.session_state.result, st.session_state.alert_out
    if result is not None:
        st.divider()
        st.subheader("Rule-engine assessment")
        level = result.assessment.level.name
        {"NORMAL": st.success, "ABNORMAL": st.warning}.get(level, st.error)(level)
        if out and out.get("type"):
            st.write(f"Alert created: **{BADGE[out['type']]}**" +
                     (f" · recheck {out['howto']}" if out["type"] == "recheck" else ""))
        for f in result.assessment.findings:
            fn = st.info if f.personalized else {"SEVERE": st.error, "ABNORMAL": st.warning}.get(f.level.name, st.success)
            fn(f"**{f.vital.upper()}** — {f.reason}")
        for x in result.assessment.combination_reasons:
            st.error(x)

        if result.confidence is not None:
            st.subheader("Multi-dimension confidence")
            cf, ci = result.confidence.final, result.confidence.initial
            st.write(f"**Confidence analysis:** {cf.label()} (weakest {cf.overall:.2f}; threshold {cf.threshold})"
                     + (" — sufficient" if cf.sufficient else " — weak: " + ", ".join(cf.weak)))
            for k, d in cf.dims.items():
                a, b, c = st.columns([3, 2, 5])
                before = ci.dims[k].score
                a.markdown(f"**{k}** · {d.name}")
                b.progress(min(1.0, d.score), text=f"{d.score:.2f}" + (f" (was {before:.2f})" if abs(before - d.score) >= 0.01 else ""))
                c.caption(" ".join(d.reasons))
            log = [e for e in result.confidence.log if e.get("dimension") != "-"]
            if log:
                with st.expander("Targeted retrieval / structured verification"):
                    for e in log:
                        st.write(f"**{e['dimension']}**: {e['action']}" + (f" {e['detail']}" if e.get("detail") else ""))
        if result.retrieved:
            with st.expander("RAG: retrieved medical knowledge"):
                for chunk in result.retrieved:
                    st.write(chunk)

        if result.output is None and result.followup_question:
            st.divider()
            followup_block(pid, use_ollama)
        elif result.output is not None:
            st.divider()
            st.subheader("Agent response")
            st.write(result.output.message)
            report_block(result, use_ollama)

    with st.expander("Alert history for this patient"):
        for al in store.alerts_for_patient(pid):
            st.write(f"{al['created_at'][:16]} · {BADGE.get(al['type'], al['type'])} · {al['status']} · "
                     f"{al['message'][:120]}" + (f" · {al['resolution']}" if al["resolution"] else ""))
    saved_reports(pid)
    st.divider()
    question_block(p, use_ollama)


if is_doctor:
    doctor_view()
else:
    patient_view()

st.divider()
st.caption("Prototype only. Synthetic data. Not a medical diagnostic or emergency service. "
           + ("Urgent alerts place real phone calls (Twilio configured)." if CALLS_ON
              else "Alert calls are simulated (Twilio not configured)."))
