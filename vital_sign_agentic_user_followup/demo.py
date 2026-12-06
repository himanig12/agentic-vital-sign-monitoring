import argparse, os
from datetime import date, timedelta
from database import PatientDB
from history import KeywordRetriever, NullRetriever
from pipeline import run
from report import generate_report
from rules import load_rulebook

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--ollama", action="store_true")
ap.add_argument("--knowledge", default=os.path.join(HERE, "medical_knowledge.txt"))
ap.add_argument("--db", default=os.path.join(HERE, "vitals.db"))
ap.add_argument("--reports", default=os.path.join(HERE, "reports"),
                help="folder to write the generated PDF/HTML reports")
args = ap.parse_args()

if args.ollama:
    from llm import ollama_llm as llm
else:
    llm = lambda prompt: ""   # empty -> deterministic fallbacks/templates

rulebook = load_rulebook(os.path.join(HERE, "rulebook.json"))
# First run creates vitals.db from patients.json (synthetic history shifted so
# the newest reading is yesterday; see README).
store = PatientDB(args.db, seed_json=os.path.join(HERE, "patients.json"), rulebook=rulebook,
                  shift_to=date.today() - timedelta(days=1))
retriever = KeywordRetriever.from_file(args.knowledge) if os.path.exists(args.knowledge) else NullRetriever()
os.makedirs(args.reports, exist_ok=True)

# (title, patient, vitals, measurement context, follow-up answers)
cases = [
    ("Personalized baseline: 130/90 for hypothyroid patient", "P001",
     {"sbp": 130, "dbp": 90, "hr": 68, "rr": 15, "spo2": 98, "bgl": 95}, {}, {}),
    ("Same 130/90 for healthy patient, context unknown", "P002",
     {"sbp": 130, "dbp": 90, "hr": 72, "rr": 15, "spo2": 98, "bgl": 95}, {}, None),
    ("Same, after answering the follow-up (rested = yes)", "P002",
     {"sbp": 130, "dbp": 90, "hr": 72, "rr": 15, "spo2": 98, "bgl": 95}, {},
     {"followup_key": "rested", "followup": "yes"}),
    ("Severe case", "P003",
     {"sbp": 180, "dbp": 120, "hr": 76, "rr": 16, "spo2": 98, "bgl": 100}, {}, {}),
    ("Combination escalation", "P005",
     {"sbp": 120, "dbp": 80, "hr": 105, "rr": 23, "spo2": 93, "bgl": 100}, {"rested": "yes"}, {}),
    ("Isolated low SpO2 (possible probe error)", "P014",
     {"sbp": 118, "dbp": 76, "hr": 72, "rr": 15, "spo2": 92, "bgl": 95}, {"rested": "yes"}, {}),
]

for title, pid, vitals, ctx, answers in cases:
    r = run(pid, vitals, store=store, retriever=retriever, llm=llm, rulebook=rulebook,
            answers=answers, context=ctx)
    print(f"\n=== {title}")
    print("patient:", pid, "| level:", r.assessment.level.name)
    c = r.confidence
    print("confidence (before):", c.initial.vector(), "weak:", c.initial.weak)
    for e in c.log:
        if e.get("dimension") != "-":
            print(f"  verify {e['dimension']}: {e.get('detail') or e['action']}")
    print("confidence (after): ", c.final.vector(), "->", c.final.label())
    if r.output is None:
        print("follow-up question:", r.followup_question, f"[{r.followup_key}]")
        continue
    print("agent:", r.output.agent)
    for f in r.assessment.findings:
        print(" -", f.reason)
    if r.assessment.combination_reasons:
        print("combination:", r.assessment.combination_reasons)
    print("message:", r.output.message)
    if r.output.alert:
        print("emergency alert pending:", r.output.alert.pending)
    rep = generate_report(store, r, llm if args.ollama else None)
    base = os.path.join(args.reports, rep["report_id"])
    with open(base + ".pdf", "wb") as f:
        f.write(rep["pdf"])
    with open(base + ".html", "w", encoding="utf-8") as f:
        f.write(rep["html"])
    print("report:", base + ".pdf", f"(explanation: {rep['explanation_source']})")
