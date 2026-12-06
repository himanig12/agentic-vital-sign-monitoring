"""Background escalation checker.

Streamlit only runs while someone has the page open, so recheck deadlines and
the 5-minute doctor-acknowledgement window are also checked here, every minute,
even when nobody is looking at the app.

    python escalation_worker.py            # runs until stopped (Ctrl + C)
    python escalation_worker.py --once     # one check, then exit
"""
import argparse
import logging
import os
import time

from alerts import check_escalations
from database import PatientDB

HERE = os.path.dirname(os.path.abspath(__file__))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(HERE, "vitals.db"))
ap.add_argument("--every", type=int, default=60, help="seconds between checks")
ap.add_argument("--once", action="store_true")
args = ap.parse_args()

if not os.path.exists(args.db):
    raise SystemExit(f"{args.db} not found. Start the app once (or run migrate_json_to_db.py) first.")
store = PatientDB(args.db)
while True:
    for line in check_escalations(store):
        logging.info(line)
    if args.once:
        break
    time.sleep(args.every)
