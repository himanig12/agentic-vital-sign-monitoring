"""Patient database and lightweight medical-knowledge RAG."""
from __future__ import annotations
import json, math, re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from statistics import mean, pstdev

@dataclass
class PatientProfile:
    patient_id: str
    name: str = ""
    age: int | None = None
    sex: str = ""
    conditions: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    # Personalized baseline is now the rolling weekly average for each vital.
    baseline: dict[str, float] = field(default_factory=dict)
    # Optional variation band used only to decide whether an abnormal reading is
    # still close to the patient's recent personal pattern.
    baseline_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    notes: str = ""
    emergency_contact: dict = field(default_factory=dict)

    @property
    def expected(self):
        return self.baseline

class PatientStore:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self._path = path
        self._patients = {}
        for pid, p in raw.items():
            old_baseline = p.get("baseline", {})
            baseline = {}
            for k, v in old_baseline.items():
                # Backward compatible with the old [low, high] baseline format.
                baseline[k] = float(sum(v) / 2) if isinstance(v, (list, tuple)) else float(v)

            self._patients[pid] = PatientProfile(
                patient_id=pid, name=p.get("name",""), age=p.get("age"),
                sex=p.get("sex",""), conditions=p.get("conditions",[]),
                medications=p.get("medications",[]),
                baseline=baseline,
                baseline_range={k: tuple(v) for k, v in p.get("baseline_range", {}).items()},
                history=p.get("history",[]), notes=p.get("notes",""),
                emergency_contact=p.get("emergency_contact", {})
            )

    def get(self, patient_id):
        return self._patients.get(patient_id)

    def _save(self):
        """Persist the in-memory patient history/baseline back to patients.json."""
        raw = {}
        for pid, p in self._patients.items():
            raw[pid] = {
                "name": p.name,
                "age": p.age,
                "sex": p.sex,
                "conditions": p.conditions,
                "medications": p.medications,
                "baseline": {k: round(float(v), 2) for k, v in p.baseline.items()},
                "baseline_range": {
                    k: [round(float(v[0]), 2), round(float(v[1]), 2)]
                    for k, v in p.baseline_range.items()
                },
                "history": p.history,
                "notes": p.notes,
                "emergency_contact": p.emergency_contact,
            }
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)

    def record_vitals(self, patient_id, vitals, rulebook, record_date=None):
        """Add/update today's reading and refresh the rolling weekly baseline.

        A second analysis on the same day replaces that day's stored reading,
        preventing duplicate measurements from biasing the weekly average.
        """
        profile = self.get(patient_id)
        if profile is None:
            return None

        record_date = record_date or date.today()
        date_str = record_date.isoformat()

        # Determine whether the day is severe before it can enter the baseline.
        from rules import assess
        assessment = assess(vitals, rulebook, {})
        record = {
            "date": date_str,
            "vitals": {k: float(v) for k, v in vitals.items()},
            "severity": assessment.level.name,
        }

        replaced = False
        for i, old in enumerate(profile.history):
            if old.get("date") == date_str:
                profile.history[i] = record
                replaced = True
                break
        if not replaced:
            profile.history.append(record)

        profile.history.sort(key=lambda x: x.get("date", ""))
        self.refresh_baseline(patient_id, rulebook, reference_date=record_date)
        self._save()
        return assessment

    def refresh_baseline(self, patient_id, rulebook, reference_date=None, n_days=7,
                         exclude_date=None):
        """Compute the baseline from the latest seven recorded days.

        Any day containing a SEVERE reading is excluded completely. This keeps
        an acute severe episode from shifting the patient's personal baseline.
        The baseline value is the arithmetic mean of the remaining non-severe
        days. A mean +/- one population standard deviation is retained as a
        personalization band for the rule engine.
        """
        profile = self.get(patient_id)
        if profile is None:
            return

        reference_date = reference_date or date.today()
        unique_dates = sorted(
            {
                row.get("date") for row in profile.history
                if row.get("date") and row.get("date") != (
                    exclude_date.isoformat() if hasattr(exclude_date, "isoformat") else exclude_date
                )
            },
            reverse=True
        )
        selected_dates = unique_dates[:n_days]
        if not selected_dates:
            return

        from rules import assess
        rows_by_date = {d: [] for d in selected_dates}
        for row in profile.history:
            d = row.get("date")
            if d in rows_by_date:
                rows_by_date[d].append(row)

        usable_rows = []
        for d in selected_dates:
            rows = rows_by_date[d]
            day_severe = any(
                row.get("severity") == "SEVERE" or
                assess(row.get("vitals", {}), rulebook, {}).level.name == "SEVERE"
                for row in rows
            )
            if not day_severe:
                usable_rows.extend(rows)

        if not usable_rows:
            return  # keep the previous baseline if all seven days were severe

        vitals_names = ["sbp", "dbp", "hr", "rr", "spo2", "bgl"]
        new_baseline = {}
        new_ranges = {}
        for vital in vitals_names:
            values = [
                float(row["vitals"][vital])
                for row in usable_rows
                if vital in row.get("vitals", {})
            ]
            if not values:
                continue
            avg = mean(values)
            sd = pstdev(values) if len(values) > 1 else 0.0
            new_baseline[vital] = avg
            new_ranges[vital] = (avg - sd, avg + sd)

        if new_baseline:
            profile.baseline = new_baseline
            profile.baseline_range = new_ranges

    def initialize_baselines(self, rulebook):
        """Refresh every patient's baseline from their available history."""
        for pid in self._patients:
            self.refresh_baseline(pid, rulebook)

_TOKEN = re.compile(r"[a-z0-9]+")

def _tokens(text):
    return _TOKEN.findall(text.lower())

class KeywordRetriever:
    """Small local RAG retriever for the prototype knowledge book."""
    def __init__(self, text, chunk_chars=800):
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        self.chunks, buf = [], ""
        for p in paras:
            if buf and len(buf)+len(p) > chunk_chars:
                self.chunks.append(buf); buf = p
            else:
                buf = f"{buf}\n\n{p}".strip()
        if buf: self.chunks.append(buf)

        self._tok = [Counter(_tokens(c)) for c in self.chunks]
        df = Counter(t for c in self._tok for t in c)
        n = max(len(self.chunks), 1)
        self._idf = {t: math.log(1+n/d) for t,d in df.items()}

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(f.read())

    def retrieve(self, query, k=3):
        q = set(_tokens(query))
        scored = []
        for chunk, tf in zip(self.chunks, self._tok):
            score = sum(
                self._idf.get(t, 0) * (1 + math.log(tf[t]))
                for t in q if t in tf
            )
            if score > 0:
                scored.append((score, chunk))
        scored.sort(reverse=True, key=lambda x:x[0])
        return [x[1] for x in scored[:k]]

class NullRetriever:
    def retrieve(self, query, k=3):
        return []
