"""SQLite patient database.

Replaces the flat ``patients.json`` file with a relational database
(``vitals.db``). SQLite ships with Python, so no server or extra install is
needed, and the same SQL works on PostgreSQL/MySQL later if required.

Tables
------
patients            one row per patient (demographics, notes)
conditions          patient_id -> condition          (many per patient)
medications         patient_id -> medication         (many per patient)
emergency_contacts  patient_id -> name, phone, relation
readings            one row per patient per day: sbp, dbp, hr, rr, spo2, bgl,
                    rule-engine severity, measurement context (JSON)
baselines           cached rolling weekly baseline per patient per vital
assessments         every analysed reading: level + confidence vector + final
                    structured assessment (JSON)
reports             generated patient-facing reports (HTML stored in the DB)
users               login accounts: doctors and patients (salted PBKDF2 hashes)
doctor_patients     which doctor can see which patient
alerts              alerts routed to the patient's doctor(s): recheck / abnormal /
                    urgent, with deadlines, acknowledgement and family notification

``PatientDB`` exposes the same methods the old ``PatientStore`` had
(get, record_vitals, refresh_baseline, initialize_baselines), so the rest of
the pipeline did not need to change its logic.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import uuid
from datetime import date, datetime, timedelta
from statistics import mean, pstdev

from history import PatientProfile

VITALS = ["sbp", "dbp", "hr", "rr", "spo2", "bgl"]

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    patient_id  TEXT PRIMARY KEY,
    name        TEXT NOT NULL DEFAULT '',
    age         INTEGER,
    sex         TEXT DEFAULT '',
    notes       TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conditions (
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    condition   TEXT NOT NULL,
    PRIMARY KEY (patient_id, condition)
);

CREATE TABLE IF NOT EXISTS medications (
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    medication  TEXT NOT NULL,
    PRIMARY KEY (patient_id, medication)
);

CREATE TABLE IF NOT EXISTS emergency_contacts (
    patient_id  TEXT PRIMARY KEY REFERENCES patients(patient_id) ON DELETE CASCADE,
    name        TEXT DEFAULT '',
    phone       TEXT DEFAULT '',
    relation    TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS readings (
    reading_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    reading_date  TEXT NOT NULL,          -- ISO date, one reading per day
    sbp REAL, dbp REAL, hr REAL, rr REAL, spo2 REAL, bgl REAL,
    severity      TEXT,                   -- NORMAL / ABNORMAL / SEVERE
    context_json  TEXT DEFAULT '{}',      -- resting, fasting, exercise, ...
    created_at    TEXT NOT NULL,
    UNIQUE (patient_id, reading_date)
);
CREATE INDEX IF NOT EXISTS idx_readings_patient_date
    ON readings(patient_id, reading_date);

CREATE TABLE IF NOT EXISTS baselines (
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    vital       TEXT NOT NULL,
    mean        REAL NOT NULL,
    low         REAL NOT NULL,
    high        REAL NOT NULL,
    n_days      INTEGER NOT NULL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (patient_id, vital)
);

CREATE TABLE IF NOT EXISTS assessments (
    assessment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id       TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    reading_date     TEXT NOT NULL,
    level            TEXT NOT NULL,
    confidence_json  TEXT NOT NULL,
    final_json       TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('doctor', 'patient')),
    patient_id    TEXT REFERENCES patients(patient_id) ON DELETE CASCADE,  -- patients only
    display_name  TEXT DEFAULT '',
    phone         TEXT DEFAULT '',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS doctor_patients (
    doctor_username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    PRIMARY KEY (doctor_username, patient_id)
);

-- Alerts always go to the patient's doctor(s), whoever entered the reading.
CREATE TABLE IF NOT EXISTS alerts (
    alert_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    reading_date    TEXT NOT NULL,
    type            TEXT NOT NULL,      -- recheck / abnormal / urgent
    severe          INTEGER NOT NULL DEFAULT 0,  -- 1 = rule engine said SEVERE
    status          TEXT NOT NULL,      -- open / acknowledged / resolved
    vital           TEXT DEFAULT '',    -- vital to recheck (recheck alerts)
    message         TEXT NOT NULL,      -- what the doctor sees
    entered_by      TEXT DEFAULT '',    -- 'patient' or 'doctor'
    created_at      TEXT NOT NULL,
    deadline        TEXT,               -- recheck due / doctor acknowledgement due
    acknowledged_at TEXT,
    acknowledged_by TEXT,
    resolved_at     TEXT,
    resolved_by     TEXT,
    resolution      TEXT DEFAULT '',
    patient_note    TEXT DEFAULT '',
    family_notified INTEGER NOT NULL DEFAULT 0,
    log             TEXT DEFAULT ''     -- simulated messages sent, one per line
);
CREATE INDEX IF NOT EXISTS idx_alerts_patient ON alerts(patient_id, status);

CREATE TABLE IF NOT EXISTS reports (
    report_id     TEXT PRIMARY KEY,
    patient_id    TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    reading_date  TEXT NOT NULL,
    level         TEXT NOT NULL,
    html          TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _iso(d) -> str | None:
    if d is None:
        return None
    return d.isoformat() if hasattr(d, "isoformat") else str(d)


# --------------------------------------------------------------------------
# Baseline maths (pure function, unchanged rules from the JSON version)
# --------------------------------------------------------------------------
def compute_baseline(history: list[dict], rulebook: dict, n_days: int = 7,
                     exclude_date=None):
    """Rolling baseline from the latest ``n_days`` recorded days.

    * A day containing a SEVERE reading is excluded completely.
    * ``exclude_date`` (normally today) is left out so the current reading
      cannot influence its own assessment.
    Returns (baseline_means, baseline_ranges, used_dates).
    """
    from rules import assess

    excl = _iso(exclude_date)
    dates = sorted({r["date"] for r in history if r.get("date") and r["date"] != excl},
                   reverse=True)[:n_days]
    usable = []
    used_dates = []
    for d in dates:
        rows = [r for r in history if r.get("date") == d]
        severe = any(
            r.get("severity") == "SEVERE"
            or assess(r.get("vitals", {}), rulebook, {}).level.name == "SEVERE"
            for r in rows
        )
        if not severe:
            usable.extend(rows)
            used_dates.append(d)

    base, ranges = {}, {}
    for v in VITALS:
        vals = [float(r["vitals"][v]) for r in usable if r.get("vitals", {}).get(v) is not None]
        if not vals:
            continue
        m = mean(vals)
        sd = pstdev(vals) if len(vals) > 1 else 0.0
        base[v] = m
        ranges[v] = (m - sd, m + sd)
    return base, ranges, used_dates


class PatientDB:
    """Relational replacement for the JSON ``PatientStore``."""

    def __init__(self, path: str = "vitals.db", seed_json: str | None = None,
                 rulebook: dict | None = None, shift_to: date | None = None):
        self.path = path
        new = not os.path.exists(path)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()
        if new and seed_json and os.path.exists(seed_json):
            self.import_json(seed_json, rulebook=rulebook, shift_to=shift_to)
            if rulebook is not None:
                self.initialize_baselines(rulebook)
        if seed_json and self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            self.seed_demo_users()

    def _migrate(self):
        """Add columns introduced after the first database version."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(patients)")}
        if "care_setting" not in cols:   # 'inpatient' or 'home'
            self.conn.execute("ALTER TABLE patients ADD COLUMN care_setting TEXT DEFAULT 'inpatient'")
        if "family_consent" not in cols:  # 1 = emergency contact may be informed
            self.conn.execute("ALTER TABLE patients ADD COLUMN family_consent INTEGER DEFAULT 0")

    # ------------------------------------------------------------- users
    @staticmethod
    def _hash(password: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()

    def create_user(self, username, password, role, *, patient_id=None, display_name="", phone=""):
        salt = secrets.token_hex(16)
        self.conn.execute(
            """INSERT INTO users(username, password_hash, salt, role, patient_id, display_name, phone, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (username.strip().lower(), self._hash(password, salt), salt, role, patient_id,
             display_name, phone, _now()))
        self.conn.commit()

    def verify_user(self, username, password) -> dict | None:
        r = self.conn.execute("SELECT * FROM users WHERE username=?",
                              (username.strip().lower(),)).fetchone()
        if r is None or not hmac.compare_digest(self._hash(password, r["salt"]), r["password_hash"]):
            return None
        return {k: r[k] for k in ("username", "role", "patient_id", "display_name", "phone")}

    def get_user(self, username) -> dict | None:
        r = self.conn.execute("SELECT username, role, patient_id, display_name, phone FROM users WHERE username=?",
                              (username,)).fetchone()
        return dict(r) if r else None

    def user_exists(self, username) -> bool:
        return self.conn.execute("SELECT 1 FROM users WHERE username=?",
                                 (username.strip().lower(),)).fetchone() is not None

    def assign_patient(self, doctor_username, patient_id):
        self.conn.execute("INSERT OR IGNORE INTO doctor_patients VALUES (?,?)", (doctor_username, patient_id))
        self.conn.commit()

    def patients_for_doctor(self, doctor_username) -> list[str]:
        return [r[0] for r in self.conn.execute(
            "SELECT patient_id FROM doctor_patients WHERE doctor_username=? ORDER BY patient_id",
            (doctor_username,))]

    def doctors_for_patient(self, patient_id) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            """SELECT u.username, u.display_name, u.phone FROM doctor_patients d
               JOIN users u ON u.username = d.doctor_username WHERE d.patient_id=?""", (patient_id,))]

    def seed_demo_users(self):
        """Demo accounts for the synthetic data (see README). Change for real use."""
        ids = self.list_patient_ids()
        self.create_user("doctor1", "doctor123", "doctor", display_name="Dr. Demo One", phone="9000000101")
        self.create_user("doctor2", "doctor123", "doctor", display_name="Dr. Demo Two", phone="9000000102")
        for i, pid in enumerate(ids):
            self.create_user(pid.lower(), "patient123", "patient", patient_id=pid,
                             display_name=self.conn.execute("SELECT name FROM patients WHERE patient_id=?",
                                                            (pid,)).fetchone()[0])
            self.assign_patient("doctor1", pid)
            if i >= len(ids) // 2:
                self.assign_patient("doctor2", pid)
        # A few demo patients monitored at home, all with consent to inform family.
        self.conn.execute("UPDATE patients SET family_consent=1")
        for pid in ids[-5:]:
            self.conn.execute("UPDATE patients SET care_setting='home' WHERE patient_id=?", (pid,))
        self.conn.commit()

    def patient_settings(self, patient_id) -> dict:
        r = self.conn.execute("SELECT care_setting, family_consent FROM patients WHERE patient_id=?",
                              (patient_id,)).fetchone()
        return {"care_setting": r["care_setting"] or "inpatient", "family_consent": bool(r["family_consent"])} if r else {}

    def set_patient_settings(self, patient_id, care_setting=None, family_consent=None):
        if care_setting is not None:
            self.conn.execute("UPDATE patients SET care_setting=? WHERE patient_id=?", (care_setting, patient_id))
        if family_consent is not None:
            self.conn.execute("UPDATE patients SET family_consent=? WHERE patient_id=?", (int(family_consent), patient_id))
        self.conn.commit()

    # ------------------------------------------------------------ alerts
    def create_alert(self, **f) -> int:
        f.setdefault("created_at", _now())
        f.setdefault("status", "open")
        keys = list(f)
        cur = self.conn.execute(
            f"INSERT INTO alerts({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})",
            [f[k] for k in keys])
        self.conn.commit()
        return cur.lastrowid

    def update_alert(self, alert_id, **f):
        if not f:
            return
        self.conn.execute(f"UPDATE alerts SET {', '.join(k + '=?' for k in f)} WHERE alert_id=?",
                          [*f.values(), alert_id])
        self.conn.commit()

    def append_alert_log(self, alert_id, line):
        self.conn.execute("UPDATE alerts SET log = COALESCE(log,'') || ? WHERE alert_id=?",
                          (f"{_now()}  {line}\n", alert_id))
        self.conn.commit()

    def get_alert(self, alert_id) -> dict | None:
        r = self.conn.execute("SELECT * FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
        return dict(r) if r else None

    def open_alerts(self, patient_ids=None, types=None) -> list[dict]:
        q = "SELECT * FROM alerts WHERE status IN ('open','acknowledged')"
        args = []
        if patient_ids is not None:
            if not patient_ids:
                return []
            q += f" AND patient_id IN ({','.join('?' * len(patient_ids))})"
            args += list(patient_ids)
        if types:
            q += f" AND type IN ({','.join('?' * len(types))})"
            args += list(types)
        q += " ORDER BY CASE type WHEN 'urgent' THEN 0 WHEN 'recheck' THEN 1 ELSE 2 END, created_at"
        return [dict(r) for r in self.conn.execute(q, args)]

    def alerts_for_patient(self, patient_id, limit=20) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM alerts WHERE patient_id=? ORDER BY created_at DESC LIMIT ?", (patient_id, limit))]

    # ------------------------------------------------------------------ admin
    def import_json(self, json_path: str, rulebook: dict | None = None,
                    shift_to: date | None = None) -> int:
        """One-time migration: copy every patient from patients.json.

        ``shift_to``: optional. The bundled synthetic history ends in Sep 2026;
        passing a date moves every patient's history forward by the same number
        of days so the newest stored reading falls on that date. Gaps between
        readings are unchanged. Use only for synthetic demo data.
        """
        with open(json_path, encoding="utf-8") as f:
            raw = json.load(f)
        shift_days = 0
        if shift_to is not None:
            all_dates = [r["date"] for p in raw.values() for r in p.get("history", []) if r.get("date")]
            if all_dates:
                shift_days = (shift_to - date.fromisoformat(max(all_dates))).days
        for pid, p in raw.items():
            self.add_patient(
                pid, name=p.get("name", ""), age=p.get("age"), sex=p.get("sex", ""),
                conditions=p.get("conditions", []), medications=p.get("medications", []),
                notes=p.get("notes", ""), emergency_contact=p.get("emergency_contact", {}),
                commit=False,
            )
            for row in p.get("history", []):
                sev = row.get("severity")
                if sev is None and rulebook is not None:
                    from rules import assess
                    sev = assess(row.get("vitals", {}), rulebook, {}).level.name
                d = date.fromisoformat(row["date"]) + timedelta(days=shift_days)
                self._upsert_reading(pid, d, row.get("vitals", {}), sev, row.get("context", {}))
        self.conn.commit()
        return len(raw)

    def add_patient(self, patient_id, *, name="", age=None, sex="", conditions=(),
                    medications=(), notes="", emergency_contact=None, commit=True,
                    care_setting=None, family_consent=None):
        c = self.conn
        c.execute(
            """INSERT INTO patients(patient_id, name, age, sex, notes, created_at)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(patient_id) DO UPDATE SET
                 name=excluded.name, age=excluded.age, sex=excluded.sex, notes=excluded.notes""",
            (patient_id, name, age, sex, notes, _now()),
        )
        c.execute("DELETE FROM conditions WHERE patient_id=?", (patient_id,))
        c.executemany("INSERT INTO conditions VALUES (?,?)",
                      [(patient_id, x) for x in dict.fromkeys(conditions) if x])
        c.execute("DELETE FROM medications WHERE patient_id=?", (patient_id,))
        c.executemany("INSERT INTO medications VALUES (?,?)",
                      [(patient_id, x) for x in dict.fromkeys(medications) if x])
        ec = emergency_contact or {}
        c.execute(
            """INSERT OR REPLACE INTO emergency_contacts(patient_id, name, phone, relation)
               VALUES (?,?,?,?)""",
            (patient_id, ec.get("name", ""), ec.get("phone", ""), ec.get("relation", "")),
        )
        if care_setting is not None:
            c.execute("UPDATE patients SET care_setting=? WHERE patient_id=?", (care_setting, patient_id))
        if family_consent is not None:
            c.execute("UPDATE patients SET family_consent=? WHERE patient_id=?", (int(family_consent), patient_id))
        if commit:
            c.commit()

    def next_patient_id(self) -> str:
        ids = [r[0] for r in self.conn.execute("SELECT patient_id FROM patients")]
        nums = [int(i[1:]) for i in ids if i[:1] == "P" and i[1:].isdigit()]
        return f"P{(max(nums) + 1 if nums else 1):03d}"

    def list_patient_ids(self) -> list[str]:
        return [r[0] for r in self.conn.execute(
            "SELECT patient_id FROM patients ORDER BY patient_id")]

    # Old app code used ``store._patients``; keep it working.
    @property
    def _patients(self):
        return {pid: None for pid in self.list_patient_ids()}

    # --------------------------------------------------------------- readings
    def _upsert_reading(self, pid, reading_date, vitals, severity=None, context=None):
        vals = [None if vitals.get(v) is None else float(vitals[v]) for v in VITALS]
        self.conn.execute(
            f"""INSERT INTO readings(patient_id, reading_date, {', '.join(VITALS)},
                                     severity, context_json, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(patient_id, reading_date) DO UPDATE SET
                  {', '.join(f'{v}=excluded.{v}' for v in VITALS)},
                  severity=excluded.severity, context_json=excluded.context_json,
                  created_at=excluded.created_at""",
            (pid, _iso(reading_date), *vals, severity, json.dumps(context or {}), _now()),
        )

    def get_history(self, patient_id, *, since_days: int | None = None,
                    reference_date=None, exclude_date=None) -> list[dict]:
        """Readings as the list-of-dicts format the rest of the code expects."""
        q = "SELECT * FROM readings WHERE patient_id=?"
        args: list = [patient_id]
        if since_days is not None:
            ref = reference_date or date.today()
            q += " AND reading_date >= ?"
            args.append((ref - timedelta(days=since_days)).isoformat())
        if exclude_date is not None:
            q += " AND reading_date <> ?"
            args.append(_iso(exclude_date))
        q += " ORDER BY reading_date"
        out = []
        for r in self.conn.execute(q, args):
            out.append({
                "date": r["reading_date"],
                "vitals": {v: r[v] for v in VITALS if r[v] is not None},
                "severity": r["severity"],
                "context": json.loads(r["context_json"] or "{}"),
            })
        return out

    # ---------------------------------------------------------------- profile
    def get(self, patient_id, rulebook: dict | None = None, exclude_date=None):
        """Load a PatientProfile.

        If ``rulebook`` is given, the baseline is recomputed from the readings
        table (excluding ``exclude_date``); otherwise the cached baseline is used.
        """
        p = self.conn.execute("SELECT * FROM patients WHERE patient_id=?",
                              (patient_id,)).fetchone()
        if p is None:
            return None
        conds = [r[0] for r in self.conn.execute(
            "SELECT condition FROM conditions WHERE patient_id=? ORDER BY condition", (patient_id,))]
        meds = [r[0] for r in self.conn.execute(
            "SELECT medication FROM medications WHERE patient_id=? ORDER BY medication", (patient_id,))]
        ec = self.conn.execute("SELECT name, phone, relation FROM emergency_contacts WHERE patient_id=?",
                               (patient_id,)).fetchone()
        history = self.get_history(patient_id)

        if rulebook is not None:
            base, ranges, _ = compute_baseline(history, rulebook, exclude_date=exclude_date)
        else:
            base, ranges = {}, {}
            for r in self.conn.execute("SELECT * FROM baselines WHERE patient_id=?", (patient_id,)):
                base[r["vital"]] = r["mean"]
                ranges[r["vital"]] = (r["low"], r["high"])

        return PatientProfile(
            patient_id=patient_id, name=p["name"], age=p["age"], sex=p["sex"],
            conditions=conds, medications=meds, baseline=base, baseline_range=ranges,
            history=history, notes=p["notes"],
            emergency_contact=({k: ec[k] for k in ("name", "phone", "relation") if ec[k]}
                               if ec else {}),
        )

    def refresh_baseline(self, patient_id, rulebook, reference_date=None, n_days=7,
                         exclude_date=None):
        """Recompute and cache the rolling baseline in the ``baselines`` table."""
        history = self.get_history(patient_id)
        base, ranges, used = compute_baseline(history, rulebook, n_days, exclude_date)
        if not base:
            return
        self.conn.execute("DELETE FROM baselines WHERE patient_id=?", (patient_id,))
        self.conn.executemany(
            "INSERT INTO baselines VALUES (?,?,?,?,?,?,?)",
            [(patient_id, v, base[v], ranges[v][0], ranges[v][1], len(used), _now())
             for v in base],
        )
        self.conn.commit()

    def initialize_baselines(self, rulebook):
        for pid in self.list_patient_ids():
            self.refresh_baseline(pid, rulebook)

    def record_vitals(self, patient_id, vitals, rulebook, record_date=None, context=None):
        """Insert/replace today's reading, then refresh the cached baseline."""
        from rules import assess
        record_date = record_date or date.today()
        a = assess(vitals, rulebook, {})
        self._upsert_reading(patient_id, record_date, vitals, a.level.name, context)
        self.conn.commit()
        self.refresh_baseline(patient_id, rulebook)
        return a

    # ------------------------------------------------- assessments & reports
    def save_assessment(self, patient_id, reading_date, level, confidence: dict,
                        final: dict) -> int:
        cur = self.conn.execute(
            """INSERT INTO assessments(patient_id, reading_date, level, confidence_json,
                                       final_json, created_at) VALUES (?,?,?,?,?,?)""",
            (patient_id, _iso(reading_date), level, json.dumps(confidence),
             json.dumps(final, default=str), _now()),
        )
        self.conn.commit()
        return cur.lastrowid

    @staticmethod
    def new_report_id(patient_id) -> str:
        return f"RPT-{patient_id}-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"

    def save_report(self, patient_id, reading_date, level, html, report_id=None) -> str:
        rid = report_id or self.new_report_id(patient_id)
        self.conn.execute(
            "INSERT INTO reports VALUES (?,?,?,?,?,?)",
            (rid, patient_id, _iso(reading_date), level, html, _now()),
        )
        self.conn.commit()
        return rid

    def list_reports(self, patient_id) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            """SELECT report_id, reading_date, level, created_at FROM reports
               WHERE patient_id=? ORDER BY created_at DESC""", (patient_id,))]

    def get_report_html(self, report_id) -> str | None:
        r = self.conn.execute("SELECT html FROM reports WHERE report_id=?",
                              (report_id,)).fetchone()
        return r[0] if r else None
