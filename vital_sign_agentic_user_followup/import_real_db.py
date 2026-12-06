"""Import real patient data from an external database into vitals.db.

The source database is only READ, never modified. Everything is described in
a JSON config file, so a new data format means editing the config, not the code.
See import_config.example.json and the README section "Importing real data".

    python import_real_db.py --config import_config.json --dry-run   # check only
    python import_real_db.py --config import_config.json             # import
    python import_real_db.py --config import_config.json --force     # rebuild vitals.db

Supported sources
  * SQLite file:   "url": "sqlite:///path/to/hospital.db"   (no extra install)
  * PostgreSQL:    "url": "postgresql://user:pass@host:5432/dbname"   (pip install sqlalchemy psycopg2-binary)
  * MySQL:         "url": "mysql+pymysql://user:pass@host/dbname"      (pip install sqlalchemy pymysql)
  * CSV export:    "url": "csv:///path/to/folder"   (each table = <table>.csv in that folder)

Supported layouts for the vital-sign table
  * "wide": one row per measurement time, one column per vital
  * "long": one row per single value, with a column naming the vital
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime

from database import PatientDB, VITALS
from rules import load_rulebook

HERE = os.path.dirname(os.path.abspath(__file__))

# value_in_our_unit = value * factor
UNIT_FACTORS = {
    "bgl": {"mg/dl": 1.0, "mmol/l": 18.016},
    "spo2": {"%": 1.0, "percent": 1.0, "fraction": 100.0},
    "sbp": {"mmhg": 1.0, "kpa": 7.50062},
    "dbp": {"mmhg": 1.0, "kpa": 7.50062},
    "hr": {"bpm": 1.0, "/min": 1.0},
    "rr": {"breaths/min": 1.0, "/min": 1.0},
}

YES = {"yes", "y", "true", "1", "t"}
NO = {"no", "n", "false", "0", "f"}


# ----------------------------------------------------------------- source
class Source:
    """Minimal read-only access: rows(sql_or_table) -> list[dict]."""

    def __init__(self, url: str):
        self.url = url
        self.kind = None
        if url.startswith("sqlite:///"):
            path = url[len("sqlite:///"):]
            if not os.path.exists(path):
                raise SystemExit(f"Source database not found: {path}")
            # read-only connection: the source is never modified
            self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            self.conn.row_factory = sqlite3.Row
            self.kind = "sqlite"
        elif url.startswith("csv:///"):
            self.folder = url[len("csv:///"):]
            self.kind = "csv"
        else:
            try:
                import sqlalchemy as sa
            except ImportError:
                raise SystemExit("This source needs SQLAlchemy and a driver, e.g.\n"
                                 "  pip install sqlalchemy psycopg2-binary   (PostgreSQL)\n"
                                 "  pip install sqlalchemy pymysql           (MySQL)")
            self.engine = sa.create_engine(url)
            self.sa = sa
            self.kind = "sqlalchemy"

    def rows(self, table: str | None = None, query: str | None = None, where: str | None = None):
        if self.kind == "csv":
            if query:
                raise SystemExit("Custom 'query' is not supported for CSV sources; use 'table'.")
            with open(os.path.join(self.folder, f"{table}.csv"), newline="", encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        sql = query or f"SELECT * FROM {table}" + (f" WHERE {where}" if where else "")
        if self.kind == "sqlite":
            return [dict(r) for r in self.conn.execute(sql)]
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(self.sa.text(sql))]


# ---------------------------------------------------------------- helpers
def parse_time(v):
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    if isinstance(v, (int, float)):           # unix seconds
        return datetime.fromtimestamp(v)
    s = str(v).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M", "%d-%m-%Y", "%d/%m/%Y",
                "%Y/%m/%d %H:%M", "%Y/%m/%d", "%m/%d/%Y %H:%M", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def to_float(v):
    if v is None or v == "":
        return None
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def yes_no(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    return "yes" if s in YES else ("no" if s in NO else None)


def norm_sex(v):
    s = str(v or "").strip().lower()
    return {"m": "male", "male": "male", "f": "female", "female": "female"}.get(s, s)


def age_from(dob, ref=None):
    d = parse_time(dob)
    if d is None:
        return None
    ref = ref or date.today()
    return ref.year - d.year - ((ref.month, ref.day) < (d.month, d.day))


def split_list(v, sep):
    if v is None:
        return []
    return [x.strip() for x in str(v).split(sep) if x.strip()]


# -------------------------------------------------------------- importer
class Report:
    def __init__(self):
        self.counts = defaultdict(int)
        self.warnings = defaultdict(int)
        self.examples = {}

    def warn(self, key, example=None):
        self.warnings[key] += 1
        if example is not None and key not in self.examples:
            self.examples[key] = example

    def print(self):
        print("\nSummary")
        for k, v in self.counts.items():
            print(f"  {k:<38}{v:>8}")
        if self.warnings:
            print("\nWarnings")
            for k, v in self.warnings.items():
                ex = f"   e.g. {self.examples[k]}" if k in self.examples else ""
                print(f"  {k:<38}{v:>8}{ex}")


def load_patients(src, cfg, rep):
    pc = cfg["patients"]
    col = pc["columns"]
    patients = {}
    for r in src.rows(pc.get("table"), pc.get("query"), pc.get("where")):
        pid = r.get(col["patient_id"])
        if pid is None or str(pid).strip() == "":
            rep.warn("patient row without id")
            continue
        pid = str(pid).strip()
        age = to_float(r.get(col["age"])) if col.get("age") else None
        if age is None and col.get("dob"):
            age = age_from(r.get(col["dob"]))
        p = {
            "name": str(r.get(col["name"]) or "") if col.get("name") else "",
            "age": int(age) if age is not None else None,
            "sex": norm_sex(r.get(col["sex"])) if col.get("sex") else "",
            "notes": str(r.get(col["notes"]) or "") if col.get("notes") else "",
            "conditions": [], "medications": [], "emergency_contact": {},
        }
        for key in ("conditions", "medications"):
            spec = pc.get(key) or {}
            if spec.get("column"):
                p[key] = split_list(r.get(spec["column"]), spec.get("separator", ","))
        ec = pc.get("emergency_contact") or {}
        if ec.get("name_column") or ec.get("phone_column"):
            p["emergency_contact"] = {
                "name": str(r.get(ec.get("name_column")) or "") if ec.get("name_column") else "",
                "phone": str(r.get(ec.get("phone_column")) or "") if ec.get("phone_column") else "",
            }
        patients[pid] = p
    rep.counts["patients read"] = len(patients)

    # conditions / medications stored in their own tables
    for key in ("conditions", "medications"):
        spec = pc.get(key) or {}
        if spec.get("table") or spec.get("query"):
            for r in src.rows(spec.get("table"), spec.get("query"), spec.get("where")):
                pid = str(r.get(spec["patient_id"]) or "").strip()
                val = r.get(spec["value"])
                if pid in patients and val:
                    if str(val).strip() not in patients[pid][key]:
                        patients[pid][key].append(str(val).strip())
                elif pid not in patients:
                    rep.warn(f"{key} for unknown patient", pid)
    ec = pc.get("emergency_contact") or {}
    if ec.get("table") or ec.get("query"):
        for r in src.rows(ec.get("table"), ec.get("query"), ec.get("where")):
            pid = str(r.get(ec["patient_id"]) or "").strip()
            if pid in patients:
                patients[pid]["emergency_contact"] = {
                    "name": str(r.get(ec.get("name_column")) or ""),
                    "phone": str(r.get(ec.get("phone_column")) or ""),
                    "relation": str(r.get(ec.get("relation_column")) or "") if ec.get("relation_column") else "",
                }
    return patients


def load_measurements(src, cfg, rulebook, rep):
    """Return {(pid, date): [ {time, vitals{}, context{}} , ...]} in OUR units."""
    rc = cfg["readings"]
    fmt = rc.get("format", "wide")
    units = {k: str(v).lower() for k, v in (rc.get("units") or {}).items()}
    for v, u in units.items():
        if u not in UNIT_FACTORS.get(v, {}):
            raise SystemExit(f"Unknown unit '{u}' for {v}. Known: {list(UNIT_FACTORS.get(v, {}))}")
    ctx_cols = rc.get("context_columns") or {}
    out = defaultdict(list)
    rows = src.rows(rc.get("table"), rc.get("query"), rc.get("where"))
    rep.counts["vital-sign rows read"] = len(rows)

    def convert(vital, val):
        f = UNIT_FACTORS[vital].get(units.get(vital, next(iter(UNIT_FACTORS[vital]))), 1.0)
        return round(val * f, 2)

    def plausible(vital, val, example):
        lo, hi = rulebook["vitals"][vital]["plausible"]
        if not (lo <= val <= hi):
            rep.warn(f"{vital} outside plausible range (dropped)", example)
            return False
        return True

    if fmt == "wide":
        cols = rc["columns"]
        unknown = [k for k in cols if k not in VITALS]
        if unknown:
            raise SystemExit(f"Unknown vital keys in readings.columns: {unknown}. Use {VITALS}")
        for r in rows:
            pid = str(r.get(rc["patient_id"]) or "").strip()
            t = parse_time(r.get(rc["timestamp"]))
            if not pid or t is None:
                rep.warn("row without patient id or readable time", {k: r.get(k) for k in (rc["patient_id"], rc["timestamp"])})
                continue
            vit = {}
            for v, c in cols.items():
                val = to_float(r.get(c))
                if val is None:
                    continue
                val = convert(v, val)
                if plausible(v, val, f"{pid} {t:%Y-%m-%d} {v}={val}"):
                    vit[v] = val
            ctx = {k: yes_no(r.get(c)) for k, c in ctx_cols.items()}
            ctx = {k: v for k, v in ctx.items() if v}
            if vit:
                out[(pid, t.date())].append({"time": t, "vitals": vit, "context": ctx})
            else:
                rep.warn("row with no usable vital values")
    elif fmt == "long":
        names = {}
        for v, aliases in rc["vital_names"].items():
            if v not in VITALS:
                raise SystemExit(f"Unknown vital key '{v}' in readings.vital_names. Use {VITALS}")
            for a in ([aliases] if isinstance(aliases, str) else aliases):
                names[str(a).strip().lower()] = v
        # group single values that share patient + timestamp into one measurement
        grouped = defaultdict(dict)
        for r in rows:
            pid = str(r.get(rc["patient_id"]) or "").strip()
            t = parse_time(r.get(rc["timestamp"]))
            raw_name = str(r.get(rc["vital_column"]) or "").strip().lower()
            if not pid or t is None:
                rep.warn("row without patient id or readable time")
                continue
            v = names.get(raw_name)
            if v is None:
                rep.warn("unmapped vital name (ignored)", raw_name)
                continue
            val = to_float(r.get(rc["value_column"]))
            if val is None:
                rep.warn("non-numeric value (ignored)", r.get(rc["value_column"]))
                continue
            row_unit = str(r.get(rc["unit_column"]) or "").strip().lower() if rc.get("unit_column") else None
            if row_unit and row_unit in UNIT_FACTORS[v]:
                val = round(val * UNIT_FACTORS[v][row_unit], 2)
            else:
                if row_unit:
                    rep.warn(f"unknown unit for {v} (default unit assumed)", row_unit)
                val = convert(v, val)
            if plausible(v, val, f"{pid} {t:%Y-%m-%d} {v}={val}"):
                grouped[(pid, t)][v] = val
        for (pid, t), vit in grouped.items():
            out[(pid, t.date())].append({"time": t, "vitals": vit, "context": {}})
    else:
        raise SystemExit("readings.format must be 'wide' or 'long'")
    return out


def aggregate_day(measurements, how, rep):
    """Our readings table keeps ONE row per patient per day."""
    measurements = sorted(measurements, key=lambda m: m["time"])
    if len(measurements) > 1:
        rep.counts["days with several measurements"] += 1
    if how == "latest":
        vit = {}
        for m in measurements:          # latest non-missing value per vital
            vit.update(m["vitals"])
    elif how == "first":
        vit = {}
        for m in reversed(measurements):
            vit.update(m["vitals"])
    else:  # mean
        acc = defaultdict(list)
        for m in measurements:
            for k, v in m["vitals"].items():
                acc[k].append(v)
        vit = {k: round(sum(v) / len(v), 2) for k, v in acc.items()}
    # Keep a context flag only if every measurement that day agrees
    # (e.g. one fasting and one after-meal glucose -> fasting is unknown for the day).
    ctx = {}
    keys = {k for m in measurements for k in m["context"]}
    for k in keys:
        vals = {m["context"][k] for m in measurements if k in m["context"]}
        if len(vals) == 1:
            ctx[k] = vals.pop()
        else:
            rep.counts[f"days with mixed '{k}' (set unknown)"] += 1
    if len(measurements) > 1:
        ctx["n_measurements"] = len(measurements)
    return vit, ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", default=os.path.join(HERE, "vitals.db"), help="our database (target)")
    ap.add_argument("--rulebook", default=os.path.join(HERE, "rulebook.json"))
    ap.add_argument("--dry-run", action="store_true", help="read and check only, write nothing")
    ap.add_argument("--force", action="store_true", help="delete the existing target database first")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    rb = load_rulebook(args.rulebook)
    rep = Report()

    src = Source(cfg["source"]["url"])
    patients = load_patients(src, cfg, rep)
    meas = load_measurements(src, cfg, rb, rep)

    how = cfg.get("daily_aggregation", "mean")
    days = {}
    for (pid, d), ms in meas.items():
        if pid not in patients:
            rep.warn("readings for unknown patient (skipped)", pid)
            continue
        days[(pid, d)] = aggregate_day(ms, how, rep)
    rep.counts["patient-days to import"] = len(days)
    no_data = [p for p in patients if not any(k[0] == p for k in days)]
    if no_data:
        rep.warn("patients with no readings", no_data[0])
        rep.warnings["patients with no readings"] = len(no_data)

    if days:
        ds = sorted(d for _, d in days)
        print(f"Readings span {ds[0]} to {ds[-1]}")
        for v in VITALS:
            vals = [vit[v] for vit, _ in days.values() if v in vit]
            if vals:
                print(f"  {v:<5} n={len(vals):<6} min={min(vals):<8g} mean={sum(vals) / len(vals):<8.1f} max={max(vals):g}")
            else:
                print(f"  {v:<5} not present in source")

    if args.dry_run:
        rep.print()
        print("\nDry run: nothing written.")
        return

    if os.path.exists(args.db):
        if not args.force:
            rep.print()
            raise SystemExit(f"\n{args.db} already exists. Use --force to rebuild it "
                             f"(this deletes the synthetic data and saved reports).")
        os.remove(args.db)

    db = PatientDB(args.db)
    from rules import assess
    for pid, p in patients.items():
        db.add_patient(pid, commit=False, **p)
    for (pid, d), (vit, ctx) in days.items():
        sev = assess(vit, rb, {}).level.name
        db._upsert_reading(pid, d, vit, sev, ctx)
    db.conn.commit()
    db.initialize_baselines(rb)
    rep.counts["readings written"] = len(days)
    rep.print()
    print(f"\nImported into {args.db}. The source database was not modified.")


if __name__ == "__main__":
    main()
