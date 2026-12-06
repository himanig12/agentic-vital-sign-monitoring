# Vital-Sign Assessment Agent

> **Status: work in progress.** Course project at IIT Hyderabad. Everything here runs on
> synthetic patient data for now. We will switch to the real hospital dataset when we get it.

This system checks a patient's vital signs (BP, heart rate, respiratory rate, SpO2, blood glucose)
and writes a short report that the patient can understand. The main design rule is that
**the LLM never decides anything clinical**. A rule engine decides how severe a reading is.
A confidence layer checks how well that decision is supported. The LLM only writes the
plain-language explanation at the end, and the code checks that text before it is shown.

## How it works

```
vitals + history (SQLite)
  -> validation              rules.py      plausible ranges, missing values
  -> rule engine             rules.py      NORMAL / ABNORMAL / SEVERE
  -> knowledge retrieval     history.py    keyword RAG over medical_knowledge.txt
  -> confidence scoring      confidence.py six dimensions, see below
       any dimension < 0.6 -> extra retrieval / verification / follow-up question -> rescore
  -> final assessment        pipeline.py   stored in the DB
  -> explanation             report.py     LLM text, rejected if it breaks the checks
  -> patient report          report.py     PDF + HTML
```

### Confidence dimensions

Confidence never changes the severity level. It only says how well the result is supported
and which part is weak. Overall confidence is the lowest of the six scores.

| Dim | What it checks | Action when weak |
|---|---|---|
| C_B | value is close to the edge of a normal range | ask for a repeat reading |
| C_T | short, old or noisy history | pull 90 days of history and rescore |
| C_X | vitals that don't agree with each other (e.g. SBP <= DBP, low SpO2 with normal RR/HR) | verification + RAG on that pair of vitals |
| C_H | missing context (rested? caffeine? fasting?) | follow-up question |
| C_S | close to the urgent limit or getting worse | extra verification (severity is never lowered) |
| C_M | implausible value, sudden jump from baseline | re-measure |

We left out an "LLM confidence" score on purpose. The LLM does not decide anything clinical,
so it should not have a score.

### Personal baseline

Each patient's baseline is the average of their last 7 recorded days. Days with a SEVERE
reading are left out. A new reading is compared with the baseline from *before* it was added,
so the reading does not affect its own comparison.

### Explanation checks

The "What this means" paragraph comes from the LLM (Ollama, `qwen3:8b` by default). We throw
it away and use a template if it:
- mentions a number that is not in the assessment
- talks about a diagnosis or a medication change
- sounds more or less urgent than the rule engine's result

## App (Streamlit)

`streamlit run app.py` opens a login page with separate patient and doctor views.

- **Patients** see only their own readings. They can enter a new reading, answer a follow-up
  question and download their report. All the messages they see are calm.
- **Doctors** see only the patients assigned to them, the full assessment and an alert inbox.

Alerts always go to the doctor, no matter who entered the reading:

| Reading | Doctor gets | Patient sees |
|---|---|---|
| Normal | logged | "Your readings look fine" |
| Abnormal | review alert | "Your doctor has been informed" |
| Abnormal, likely a measurement problem | recheck alert, 15 min deadline | "Please take one more reading" |
| Recheck still abnormal / no recheck | urgent | — |
| Severe | urgent at once, the patient can't cancel it | "Please stay seated" |

When a reading is severe, the emergency contact is called only with the patient's consent.
For inpatients, this happens if no doctor acknowledges the alert within 5 minutes. For home
monitoring, it happens straight away. Calls go through Twilio (`notify.py`). Without a config
file, the calls are only simulated and logged. `escalation_worker.py` checks the deadlines
every minute, even when nobody has the app open.

Demo logins (synthetic data only): `doctor1` / `doctor2` with password `doctor123`, and
`p001`–`p030` with password `patient123`. Passwords are stored as salted PBKDF2 hashes.

## Running it

```bash
pip install -r requirements.txt
python demo.py                 # one assessment from the command line, no LLM
python demo.py --ollama        # with the local LLM
streamlit run app.py
```

On the first run, `vitals.db` is built from `patients.json`. The synthetic history is
moved forward in time so that the latest reading is from yesterday. Without this, every
patient would look stale. To rebuild, delete `vitals.db`.

## Data

- `database.py` uses SQLite and stores patients, conditions, medications, emergency contacts,
  daily readings, baselines, assessments and reports.
- `import_real_db.py` maps an external database into the same schema: SQLite, Postgres,
  MySQL or a folder of CSV files. You set the table and column names in `import_config.json`
  (see the example file). It can also convert units (mmol/L to mg/dL, SpO2 as a fraction to %).
  Run it with `--dry-run` first to check value ranges and unknown IDs.
- `vitals.db`, `reports/` and any config files with credentials are gitignored. Do not
  commit real patient data.

## To do

- [ ] Run the pipeline on the real patient database (vitals, past conditions, medications)
- [ ] Tune the rulebook thresholds and confidence margins on the real data
- [ ] Replace keyword retrieval with embedding-based retrieval
- [ ] Get feedback from clinicians on the report wording
- [ ] Add tests for the rule engine and confidence scoring

## Disclaimer

This is a research prototype. The rulebook has not been clinically validated, and the
system must not be used for real clinical decisions.
