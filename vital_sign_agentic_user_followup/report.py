"""Patient-facing report generation.

Structured final assessment  ->  constrained LLM explanation  ->  report

The LLM only writes the short "What this means" paragraph. Its output is
checked before use (``check_explanation``):
  * every number it mentions must appear in the structured assessment,
  * no diagnosis or medication-change language,
  * its urgency must match the rule-engine level.
If any check fails (or no LLM is running) a deterministic template is used.

Outputs: a self-contained HTML page (stored in the ``reports`` table) and a
PDF (ReportLab) for download/printing.
"""
from __future__ import annotations

import html as _html
import io
import re
from datetime import datetime

from confidence import DIMENSIONS

NAMES = {
    "sbp": "Blood pressure – systolic (top number)",
    "dbp": "Blood pressure – diastolic (bottom number)",
    "hr": "Heart rate",
    "rr": "Breathing rate",
    "spo2": "Oxygen level (SpO₂)",
    "bgl": "Blood glucose",
}
SHORT = {"sbp": "Systolic BP", "dbp": "Diastolic BP", "hr": "Heart rate",
         "rr": "Breathing rate", "spo2": "SpO₂", "bgl": "Glucose"}

PLAIN_DIM = {
    "C_B": "Each reading on its own",
    "C_T": "Your past readings",
    "C_X": "How the readings fit together",
    "C_H": "Context (rest, food, caffeine, conditions)",
    "C_S": "Severity and trend",
    "C_M": "Quality of the measurement",
}

LEVEL_TEXT = {
    "NORMAL": ("No concerns found", "Your readings are within the expected range or usual for you."),
    "ABNORMAL": ("Needs attention", "One or more readings are outside the expected range."),
    "SEVERE": ("Please get medical help now", "Some readings need prompt medical attention. Sit down, stay calm, and contact a doctor or emergency services."),
}
LEVEL_COLOR = {"NORMAL": "#1f7a4d", "ABNORMAL": "#b26b00", "SEVERE": "#b3261e"}
# Soft tinted banners (background, left accent, text). No solid red block, so the
# report does not look alarming; the wording carries the urgency.
LEVEL_TINT = {"NORMAL": ("#eef8f2", "#5fae84", "#1f5c3d"),
              "ABNORMAL": ("#fff6e8", "#e0a24a", "#7a4a00"),
              "SEVERE": ("#fdeeee", "#e08a85", "#8c2a24")}


def _clean(c):
    return c.replace("Synthetic prototype combination rule: ", "").strip()


def _status(f):
    if f["level"] == "SEVERE":
        return "Urgent", "SEVERE"
    if f["level"] == "ABNORMAL":
        return ("High" if f["direction"] == "high" else "Low"), "ABNORMAL"
    if f["personalized"]:
        return "Usual for you", "PERSONAL"
    return "Normal", "NORMAL"


# ----------------------------------------------------------- explanation
def template_explanation(final: dict) -> str:
    level = final["level"]
    out = []
    ab = [f for f in final["findings"] if f["level"] in ("ABNORMAL", "SEVERE")]
    pers = [f for f in final["findings"] if f["personalized"]]
    if level == "SEVERE":
        out.append("Some of today's readings are in the range that needs urgent medical attention: " +
                   "; ".join(f"{SHORT[f['vital']]} {f['value']:g} {f['unit']}" for f in ab) +
                   ". Please get medical help now rather than waiting.")
    elif level == "ABNORMAL":
        out.append("Some of today's readings are outside the expected range: " +
                   "; ".join(f"{SHORT[f['vital']]} {f['value']:g} {f['unit']} "
                             f"({'higher' if f['direction'] == 'high' else 'lower'} than "
                             f"{f['normal'][0]}–{f['normal'][1]})" for f in ab) +
                   ". This is not an emergency, but it should be rechecked.")
    else:
        out.append("Today's readings do not show anything that needs action.")
    if pers:
        out.append("Some values are outside the general range but similar to your own recent readings: " +
                   ", ".join(f"{SHORT[f['vital']]} {f['value']:g} (your usual about {f['baseline']:g})"
                             for f in pers if f["baseline"] is not None) +
                   ". Being usual for you does not by itself mean it is ideal, so mention it at your next check-up.")
    for c in final.get("combination_reasons", []):
        out.append("The combination of readings was also flagged: " + _clean(c))
    return " ".join(out)


_BANNED = [
    r"\byou have (?:a |an )?(?:hypertension|diabetes|heart|infection|disease|condition)",
    r"\bdiagnos(?:is|ed|e)\b", r"\bstop taking\b", r"\bincrease (?:your )?(?:dose|dosage)\b",
    r"\breduce (?:your )?(?:dose|dosage)\b", r"\bdouble (?:your )?dose\b", r"\bskip (?:your )?(?:medicine|medication|dose)\b",
]


def _numbers_in_facts(final):
    nums = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            nums.add(round(float(x), 1))
        elif isinstance(x, str):
            for n in re.findall(r"\d+(?:\.\d+)?", x):
                nums.add(round(float(n), 1))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk({k: v for k, v in final.items() if k != "agent_message"})
    nums |= {5.0, 30.0, 8.0}  # numbers used in standard advice text
    return nums


def check_explanation(text: str, final: dict) -> list[str]:
    problems = []
    low = text.lower()
    allowed = _numbers_in_facts(final)
    for n in re.findall(r"\d+(?:\.\d+)?", text):
        v = round(float(n), 1)
        if v not in allowed and not any(abs(v - a) <= 0.05 * max(1, a) for a in allowed):
            problems.append(f"number {n} not in the assessment")
    for pat in _BANNED:
        if re.search(pat, low):
            problems.append(f"forbidden phrase: {pat}")
    level = final["level"]
    if level == "SEVERE" and not re.search(r"urgent|emergency|immediate|right away|now", low):
        problems.append("does not convey urgency for a SEVERE result")
    if level == "NORMAL" and re.search(r"\b(emergency|urgent|immediately)\b", low):
        problems.append("adds urgency to a NORMAL result")
    if level == "ABNORMAL" and re.search(r"\b(nothing to worry|all normal|completely normal)\b", low):
        problems.append("downplays an ABNORMAL result")
    return problems


def explain(final: dict, llm=None) -> tuple[str, str, list[str]]:
    """Return (text, source, problems). source is 'llm' or 'template'."""
    fallback = template_explanation(final)
    if llm is None:
        return fallback, "template", []
    facts = [f"OVERALL LEVEL (fixed by rule engine): {final['level']}"]
    for f in final["findings"]:
        facts.append(f"- {SHORT[f['vital']]}: {f['value']:g} {f['unit']} | general range "
                     f"{f['normal'][0]}-{f['normal'][1]} | personal usual "
                     f"{f['baseline'] if f['baseline'] is not None else 'n/a'} | status {_status(f)[0]}")
    facts += [f"- combination: {c}" for c in final.get("combination_reasons", [])]
    facts.append(f"CONTEXT: {final.get('context') or 'not provided'}")
    prompt = (
        "You write the 'What this means' paragraph of a patient-facing vital-sign report.\n"
        "Rules: use ONLY the facts below; do not add numbers that are not in the facts; do not diagnose; "
        "do not suggest starting, stopping or changing any medicine; keep the overall level exactly as given; "
        "if the level is SEVERE say clearly that urgent medical help is needed now; plain language for a "
        "non-medical reader; 3 to 5 sentences; no headings, no bullet points.\n\nFACTS:\n" + "\n".join(facts))
    try:
        text = (llm(prompt) or "").strip()
    except Exception:
        text = ""
    if not text:
        return fallback, "template", ["LLM unavailable"]
    problems = check_explanation(text, final)
    if problems:
        return fallback, "template", problems
    return text, "llm", []


# ----------------------------------------------------------------- HTML
def _e(x):
    return _html.escape(str(x))


def _fmt(v):
    return "" if v is None else f"{v:g}"


# ------------------------------------------------------- report content
SERVICE_NAME = "Vital-Sign Monitoring Service"
SERVICE_SUB = "Agentic AI Vital-Sign Assessment · Research Prototype"

PARAM = {
    "sbp": "Blood Pressure – Systolic", "dbp": "Blood Pressure – Diastolic",
    "hr": "Pulse / Heart Rate", "rr": "Respiratory Rate",
    "spo2": "Oxygen Saturation (SpO2)", "bgl": "Blood Glucose (random)",
}

# General, low-risk precautions per abnormal vital and direction.
# They never involve starting, stopping or changing medicines.
PRECAUTIONS = {
    ("sbp", "high"): ["Sit and rest quietly; avoid heavy exertion until the reading is rechecked.",
                      "Limit salt, caffeine and smoking, especially in the 30 minutes before measuring.",
                      "Measure seated, back supported, arm at heart level, same arm each time."],
    ("dbp", "high"): ["Sit and rest quietly; avoid heavy exertion until the reading is rechecked.",
                      "Limit salt, caffeine and smoking, especially in the 30 minutes before measuring."],
    ("sbp", "low"): ["Get up slowly from lying or sitting; sit or lie down if you feel dizzy.",
                     "Drink fluids unless your doctor has asked you to limit them."],
    ("dbp", "low"): ["Get up slowly from lying or sitting; sit or lie down if you feel dizzy."],
    ("hr", "high"): ["Rest and avoid caffeine, energy drinks and strenuous activity until rechecked.",
                     "Drink water if you may be dehydrated, have a fever or have been sweating a lot."],
    ("hr", "low"): ["Avoid driving or climbing if you feel dizzy, weak or faint."],
    ("rr", "high"): ["Sit upright and rest; avoid exertion.",
                     "Make sure the room is well ventilated."],
    ("rr", "low"): ["Make sure someone stays with you, especially if you feel unusually drowsy."],
    ("spo2", "low"): ["Recheck with warm hands, still finger and no nail polish on the measuring finger.",
                      "Sit upright and rest; avoid exertion until the reading is rechecked."],
    ("bgl", "high"): ["Drink water and avoid sugary food and drinks until rechecked.",
                      "Recheck glucose in a few hours and note whether you had eaten."],
    ("bgl", "low"): ["If you can swallow safely, take a fast sugar source (glucose tablets, fruit juice) "
                     "and recheck after 15 minutes.",
                     "Do not drive until your glucose is back in range."],
}
GENERAL_PRECAUTIONS = [
    "Take your usual medicines exactly as prescribed; do not start, stop or change any medicine without your doctor.",
    "Keep a written log of your readings with the date and time and bring it to your next appointment.",
]
SEVERE_PRECAUTIONS = [
    "Do not drive yourself; ask someone to take you or call emergency services.",
    "Ask someone to stay with you until you have been seen.",
    "Carry this report with you.",
]
EMERGENCY_SIGNS = [
    "Chest pain, pressure or tightness",
    "Severe shortness of breath or difficulty speaking",
    "Fainting, confusion or unusual drowsiness",
    "Sudden weakness or numbness of the face, arm or leg, or slurred speech",
    "Bluish lips or face",
    "Severe headache or blurred vision",
]
FOLLOW_UP = {
    "NORMAL": "Continue routine monitoring as advised by your doctor.",
    "ABNORMAL": "Recheck the abnormal reading(s) within 24 hours. If they remain outside the "
                "reference range, consult your doctor within the next few days.",
    "SEVERE": "Immediate medical assessment is required. Do not wait for a routine appointment.",
}
OVERALL = {"NORMAL": "Within normal limits", "ABNORMAL": "Abnormal – review advised",
           "SEVERE": "Urgent medical attention advised"}


def _flag(f):
    """Hospital-style flag text and css class."""
    if f["level"] == "SEVERE":
        return ("URGENT HIGH" if f["direction"] == "high" else "URGENT LOW"), "SEVERE"
    if f["level"] == "ABNORMAL":
        return ("HIGH" if f["direction"] == "high" else "LOW"), "ABNORMAL"
    if f["personalized"]:
        return "Usual for patient", "PERSONAL"
    return "", "NORMAL"


def precautions(final):
    out = []
    if final["level"] == "SEVERE":
        out += SEVERE_PRECAUTIONS
    for f in final["findings"]:
        if f["level"] in ("ABNORMAL", "SEVERE"):
            for p in PRECAUTIONS.get((f["vital"], f["direction"]), []):
                if p not in out:
                    out.append(p)
    recs = " ".join(final.get("recommendations", [])).lower()
    for g in GENERAL_PRECAUTIONS:
        if g.startswith("Take your usual medicines") and "medicines" in recs:
            continue  # already said under "What to do next"
        out.append(g)
    return out


def clinical_notes(final):
    notes = []
    for c in final.get("combination_reasons", []):
        notes.append("Combined pattern: " + _clean(c))
    for f in final["findings"]:
        if f["personalized"] and f["baseline"] is not None:
            notes.append(f"{PARAM[f['vital']]} {f['value']:g} {f['unit']} is outside the general reference "
                         f"range but consistent with this patient's recent average ({f['baseline']:g}).")
    for v, val in final.get("invalid", []):
        notes.append(f"{PARAM.get(v, v)} value {val:g} is not physiologically possible and was excluded; please re-measure.")
    if final.get("missing"):
        notes.append("Not measured: " + ", ".join(PARAM.get(v, v) for v in final["missing"]) + ".")
    ctx = final.get("context") or {}
    labels = {"rested": "Rested before measurement", "fasting": "Fasting", "caffeine": "Caffeine in last 30 min",
              "exercise": "Exercise in last 30 min", "symptoms": "Breathlessness / chest pain / dizziness",
              "repeated": "Repeat measurement similar"}
    if ctx:
        notes.append("Measurement conditions: " + "; ".join(f"{labels.get(k, k)}: {v}" for k, v in ctx.items()) + ".")
    return notes


# ----------------------------------------------------------------- HTML
CSS = """
*{box-sizing:border-box}body{font-family:Arial,Helvetica,sans-serif;color:#1a202c;margin:0;background:#eef0f3}
.page{max-width:820px;margin:20px auto;background:#fff;padding:30px 40px;border:1px solid #d5dae1}
.top{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:3px solid #1f3a5f;padding-bottom:10px}
.svc{font-size:19px;font-weight:700;color:#1f3a5f;letter-spacing:.02em}.svc small{display:block;font-size:11.5px;font-weight:400;color:#4a5568;letter-spacing:0;margin-top:2px}
.title{font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:#1f3a5f;text-align:right}
.title small{display:block;font-weight:400;color:#4a5568;letter-spacing:0;text-transform:none;margin-top:3px}
table.demo{width:100%;border-collapse:collapse;margin-top:14px;font-size:12.5px}
.demo td{border:1px solid #cfd6df;padding:6px 8px}.demo td.k{background:#f5f7fa;color:#4a5568;width:16%;font-weight:600}
.overall{margin-top:16px;padding:10px 14px;border-left:5px solid;border-radius:3px;font-size:13px}
.overall b{font-size:14.5px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:#fff;background:#1f3a5f;margin:20px 0 8px;padding:5px 8px}
table.res{width:100%;border-collapse:collapse;font-size:12.5px}
.res th{text-align:left;background:#f5f7fa;border-bottom:1.5px solid #9aa5b4;padding:6px 8px;font-size:11.5px;color:#2d3748}
.res td{padding:7px 8px;border-bottom:1px solid #e2e8f0}.res td.v{font-weight:700}
.flag{font-weight:700;font-size:11.5px}.ABNORMAL{color:#9a5b00}.SEVERE{color:#9c3a34}.PERSONAL{color:#2f4fb5;font-weight:600}
tr.rowABNORMAL td{background:#fffaf0}tr.rowSEVERE td{background:#fdf3f3}
p{font-size:13px;line-height:1.55;margin:4px 0}ul{margin:4px 0 0 18px;padding:0}li{font-size:13px;margin:3px 0;line-height:1.45}
.em{border:1px solid #e3b4b0;background:#fdf6f5;padding:8px 12px;border-radius:3px}.em ul{columns:2}
.small{font-size:11px;color:#4a5568}
.end{text-align:center;font-size:11px;letter-spacing:.15em;color:#4a5568;margin:22px 0 6px}
.foot{border-top:1px solid #cfd6df;padding-top:8px;font-size:10.5px;color:#4a5568;line-height:1.5}
@media print{body{background:#fff}.page{border:none;margin:0;max-width:none}h2,.res th{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def build_html(final: dict, history: list[dict], explanation: str, report_id: str,
               generated_at: datetime | None = None, explanation_source: str = "template") -> str:
    generated_at = generated_at or datetime.now()
    p = final["patient"]
    level = final["level"]
    bg, accent, fg = LEVEL_TINT[level]
    title, sub = LEVEL_TEXT[level]

    rows = []
    for f in final["findings"]:
        flag, cls = _flag(f)
        rows.append(f"<tr class='row{cls}'><td>{_e(PARAM[f['vital']])}</td><td class='v'>{f['value']:g}</td>"
                    f"<td>{_e(f['unit'])}</td><td>{f['normal'][0]} – {f['normal'][1]}</td>"
                    f"<td>{_fmt(f['baseline'])}</td><td class='flag {cls}'>{_e(flag)}</td></tr>")
    for v in final.get("missing", []):
        rows.append(f"<tr><td>{_e(PARAM.get(v, v))}</td><td colspan=5 class='small'>Not measured</td></tr>")

    notes = "".join(f"<li>{_e(n)}</li>" for n in clinical_notes(final))
    prec = "".join(f"<li>{_e(x)}</li>" for x in precautions(final))
    recs = "".join(f"<li>{_e(r)}</li>" for r in final.get("recommendations", []))
    em = "".join(f"<li>{_e(x)}</li>" for x in EMERGENCY_SIGNS)
    hist = history[-7:]
    hist_rows = "".join(
        f"<tr><td>{_e(r['date'])}</td><td>{_fmt(r['vitals'].get('sbp'))}/{_fmt(r['vitals'].get('dbp'))}</td>"
        + "".join(f"<td>{_fmt(r['vitals'].get(v))}</td>" for v in ("hr", "rr", "spo2", "bgl"))
        + f"<td>{_e((r.get('severity') or '').title())}</td></tr>" for r in reversed(hist))

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vital Signs Report – {_e(p['name'] or p['id'])} – {_e(final['reading_date'])}</title><style>{CSS}</style></head>
<body><div class="page">
<div class="top"><div class="svc">{SERVICE_NAME}<small>{SERVICE_SUB}</small></div>
<div class="title">Vital Signs Assessment Report<small>Report No. {_e(report_id)}</small></div></div>

<table class="demo">
<tr><td class="k">Patient Name</td><td>{_e(p['name'] or '—')}</td><td class="k">Patient ID</td><td>{_e(p['id'])}</td></tr>
<tr><td class="k">Age / Sex</td><td>{_e(p['age'] if p['age'] is not None else '—')} yrs / {_e((p['sex'] or '—').title())}</td>
<td class="k">Reading Date</td><td>{_e(final['reading_date'])}</td></tr>
<tr><td class="k">Known Conditions</td><td>{_e(', '.join(p['conditions']) or 'None recorded')}</td>
<td class="k">Report Generated</td><td>{generated_at:%d-%m-%Y %H:%M}</td></tr>
<tr><td class="k">Current Medicines</td><td colspan="3">{_e(', '.join(p['medications']) or 'None recorded')}</td></tr>
</table>

<div class="overall" style="background:{bg};border-left-color:{accent};color:{fg}">
<b>Overall assessment: {_e(OVERALL[level])}</b><br>{_e(title)}. {_e(sub)}</div>

<h2>Vital Signs</h2>
<table class="res"><tr><th>Parameter</th><th>Result</th><th>Unit</th><th>Reference Range</th><th>Patient's Usual</th><th>Flag</th></tr>
{''.join(rows)}</table>
<p class="small" style="margin-top:6px">Patient's usual = average of the patient's recent non-urgent readings (up to 7 days).</p>

<h2>Impression</h2><p>{_e(explanation)}</p>
{f'<h2>Clinical Notes</h2><ul>{notes}</ul>' if notes else ''}

<h2>Precautions</h2><ul>{prec}</ul>

<h2>What To Do Next</h2><ul>{recs}</ul>
<p style="margin-top:8px"><b>Follow-up:</b> {_e(FOLLOW_UP[level])}</p>

<h2>When To Seek Emergency Care</h2>
<div class="em"><p>Call emergency services or go to the nearest emergency department if you have any of the following:</p><ul>{em}</ul></div>

<h2>Previous Readings</h2>
<table class="res"><tr><th>Date</th><th>BP (mmHg)</th><th>Pulse</th><th>Resp. Rate</th><th>SpO2 (%)</th><th>Glucose</th><th>Status</th></tr>{hist_rows}</table>

<div class="end">*** END OF REPORT ***</div>
<div class="foot">This is a computer-generated report from a research prototype using synthetic data. It has not been reviewed
by a clinician and is not a diagnosis. Reference ranges are prototype values for adults (rulebook {_e(final.get('rulebook_version', ''))}).
If you feel unwell, seek medical help regardless of this report.</div>
</div></body></html>"""


# ------------------------------------------------------------------ PDF
def build_pdf(final: dict, history: list[dict], explanation: str, report_id: str,
              generated_at: datetime | None = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    generated_at = generated_at or datetime.now()
    p = final["patient"]
    level = final["level"]
    bg, accent, fg = LEVEL_TINT[level]
    title, sub = LEVEL_TEXT[level]
    NAVY = colors.HexColor("#1f3a5f")
    GRID = colors.HexColor("#cfd6df")
    KEYBG = colors.HexColor("#f5f7fa")

    def E(x):  # Helvetica has no subscript-2 glyph
        return _e(x).replace("₂", "2")

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#4a5568"))
    bullet = ParagraphStyle("bl", parent=body, leftIndent=10, bulletIndent=0, spaceAfter=1.5)
    W = 180 * mm

    def section(text):
        t = Table([[Paragraph(f"<font color='white'><b>{E(text.upper())}</b></font>",
                              ParagraphStyle("h", parent=body, fontSize=9))]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("TOPPADDING", (0, 0), (-1, -1), 3),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
        return [Spacer(1, 9), t, Spacer(1, 4)]

    def bullets(items):
        return [Paragraph(E(x), bullet, bulletText="•") for x in items]

    story = []
    demo = [
        ["Patient Name", E(p["name"] or "—"), "Patient ID", E(p["id"])],
        ["Age / Sex", f"{E(p['age'] if p['age'] is not None else '—')} yrs / {E((p['sex'] or '—').title())}",
         "Reading Date", E(final["reading_date"])],
        ["Known Conditions", Paragraph(E(", ".join(p["conditions"]) or "None recorded"), body),
         "Report Generated", f"{generated_at:%d-%m-%Y %H:%M}"],
        ["Current Medicines", Paragraph(E(", ".join(p["medications"]) or "None recorded"), body), "", ""],
    ]
    dt = Table(demo, colWidths=[32 * mm, 62 * mm, 32 * mm, 54 * mm])
    dt.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.6, GRID), ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (0, -1), KEYBG), ("BACKGROUND", (2, 0), (2, -2), KEYBG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("SPAN", (1, 3), (3, 3)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#4a5568")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#4a5568"))]))
    story.append(dt)
    story.append(Spacer(1, 8))

    ov = Table([[Paragraph(f"<font color='{fg}'><b>Overall assessment: {E(OVERALL[level])}</b><br/>"
                           f"{E(title)}. {E(sub)}</font>", body)]], colWidths=[W])
    ov.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                            ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(accent)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(ov)

    story += section("Vital Signs")
    data = [["Parameter", "Result", "Unit", "Reference Range", "Patient's Usual", "Flag"]]
    style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), KEYBG), ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#9aa5b4")),
             ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
             ("FONTNAME", (1, 1), (1, -1), "Helvetica-Bold"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    fcol = {"ABNORMAL": ("#fffaf0", "#9a5b00"), "SEVERE": ("#fdf3f3", "#9c3a34"), "PERSONAL": (None, "#2f4fb5")}
    for i, f in enumerate(final["findings"], start=1):
        flag, cls = _flag(f)
        data.append([E(PARAM[f["vital"]]), f"{f['value']:g}", E(f["unit"]),
                     f"{f['normal'][0]} – {f['normal'][1]}", _fmt(f["baseline"]), flag])
        if cls in fcol:
            rbg, rfg = fcol[cls]
            if rbg:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(rbg)))
            style += [("TEXTCOLOR", (5, i), (5, i), colors.HexColor(rfg)), ("FONTNAME", (5, i), (5, i), "Helvetica-Bold")]
    for v in final.get("missing", []):
        data.append([E(PARAM.get(v, v)), "—", "", "", "", "Not measured"])
    t = Table(data, colWidths=[52 * mm, 20 * mm, 24 * mm, 30 * mm, 26 * mm, 28 * mm])
    t.setStyle(TableStyle(style))
    story += [t, Spacer(1, 3), Paragraph("Patient's usual = average of the patient's recent non-urgent readings "
                                         "(up to 7 days).", small)]

    story += section("Impression") + [Paragraph(E(explanation), body)]
    notes = clinical_notes(final)
    if notes:
        story += section("Clinical Notes") + bullets(notes)
    story += section("Precautions") + bullets(precautions(final))
    story += section("What To Do Next") + bullets(final.get("recommendations", []))
    story += [Spacer(1, 3), Paragraph(f"<b>Follow-up:</b> {E(FOLLOW_UP[level])}", body)]

    em_items = [Paragraph("Call emergency services or go to the nearest emergency department if you have any of "
                          "the following:", body)] + bullets(EMERGENCY_SIGNS)
    em = Table([[em_items]], colWidths=[W])
    em.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#e3b4b0")),
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf6f5")),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(KeepTogether(section("When To Seek Emergency Care") + [em]))

    hd = [["Date", "BP (mmHg)", "Pulse", "Resp. Rate", "SpO2 (%)", "Glucose", "Status"]]
    for r in reversed(history[-7:]):
        v = r["vitals"]
        hd.append([r["date"], f"{_fmt(v.get('sbp'))}/{_fmt(v.get('dbp'))}", _fmt(v.get("hr")),
                   _fmt(v.get("rr")), _fmt(v.get("spo2")), _fmt(v.get("bgl")), (r.get("severity") or "").title()])
    ht = Table(hd, colWidths=[28 * mm, 26 * mm, 22 * mm, 24 * mm, 24 * mm, 24 * mm, 32 * mm])
    ht.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("BACKGROUND", (0, 0), (-1, 0), KEYBG),
                            ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#9aa5b4")),
                            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#e2e8f0"))]))
    story.append(KeepTogether(section("Previous Readings") + [ht]))
    story += [Spacer(1, 12),
              Paragraph("*** END OF REPORT ***", ParagraphStyle("end", parent=small, alignment=1, fontSize=8.5)),
              Spacer(1, 6),
              Paragraph("This is a computer-generated report from a research prototype using synthetic data. It has "
                        "not been reviewed by a clinician and is not a diagnosis. Reference ranges are prototype values "
                        f"for adults (rulebook {E(final.get('rulebook_version', ''))}). If you feel unwell, seek medical "
                        "help regardless of this report.", small)]

    def decorate(canvas, doc):
        canvas.saveState()
        w, h = A4
        # header on every page
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(15 * mm, h - 15 * mm, SERVICE_NAME)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#4a5568"))
        canvas.drawString(15 * mm, h - 19.5 * mm, SERVICE_SUB)
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 9.5)
        canvas.drawRightString(w - 15 * mm, h - 15 * mm, "VITAL SIGNS ASSESSMENT REPORT")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#4a5568"))
        canvas.drawRightString(w - 15 * mm, h - 19.5 * mm, f"Report No. {report_id}")
        canvas.setStrokeColor(NAVY)
        canvas.setLineWidth(2)
        canvas.line(15 * mm, h - 22 * mm, w - 15 * mm, h - 22 * mm)
        # footer
        canvas.setLineWidth(0.5)
        canvas.setStrokeColor(GRID)
        canvas.line(15 * mm, 13 * mm, w - 15 * mm, 13 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(15 * mm, 9 * mm, f"Patient: {p['name'] or '—'} ({p['id']})  ·  Reading date {final['reading_date']}")
        canvas.drawRightString(w - 15 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=27 * mm,
                      bottomMargin=18 * mm, title=f"Vital signs report {report_id}",
                      author=SERVICE_NAME).build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue()


# ---------------------------------------------------------------- facade
def generate_report(store, result, llm=None) -> dict:
    """Build HTML + PDF for a finished pipeline Result and store it in the DB."""
    final = result.final
    if final is None:
        raise ValueError("No final assessment yet (answer or skip the follow-up question first).")
    pid = final["patient"]["id"]
    history = store.get_history(pid) if hasattr(store, "get_history") else store.get(pid).history
    report_id = store.new_report_id(pid) if hasattr(store, "new_report_id") else f"RPT-{pid}-{datetime.now():%Y%m%d%H%M%S}"
    now = datetime.now()
    text, source, problems = explain(final, llm)
    html = build_html(final, history, text, report_id, now, source)
    pdf = build_pdf(final, history, text, report_id, now)
    if hasattr(store, "save_report"):
        store.save_report(pid, final["reading_date"], final["level"], html, report_id)
    return {"report_id": report_id, "html": html, "pdf": pdf,
            "explanation_source": source, "explanation_problems": problems}
