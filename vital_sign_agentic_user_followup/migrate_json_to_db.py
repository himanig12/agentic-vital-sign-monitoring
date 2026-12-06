"""Migrate patients.json into the SQLite database (vitals.db).

    python migrate_json_to_db.py                     # creates vitals.db
    python migrate_json_to_db.py --shift-to-today    # also moves the synthetic
                                                     # history so the newest
                                                     # reading is yesterday
    python migrate_json_to_db.py --force             # overwrite existing vitals.db
"""
import argparse
import os
from datetime import date, timedelta

from database import PatientDB
from rules import load_rulebook

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--json", default=os.path.join(HERE, "patients.json"))
ap.add_argument("--db", default=os.path.join(HERE, "vitals.db"))
ap.add_argument("--rulebook", default=os.path.join(HERE, "rulebook.json"))
ap.add_argument("--shift-to-today", action="store_true",
                help="synthetic data only: move history so the newest reading is yesterday")
ap.add_argument("--force", action="store_true", help="delete an existing database first")
args = ap.parse_args()

if os.path.exists(args.db):
    if not args.force:
        raise SystemExit(f"{args.db} already exists. Use --force to rebuild it.")
    os.remove(args.db)

rb = load_rulebook(args.rulebook)
db = PatientDB(args.db)
n = db.import_json(args.json, rulebook=rb,
                   shift_to=(date.today() - timedelta(days=1)) if args.shift_to_today else None)
db.initialize_baselines(rb)

c = db.conn
print(f"Imported {n} patients into {args.db}")
for t in ["patients", "conditions", "medications", "emergency_contacts", "readings", "baselines"]:
    print(f"  {t:<20}{c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>6} rows")
