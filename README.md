# FHIRFlow 2.0 — Plug-in Clinical Visit OS

FHIRFlow is a plug-in that a hospital adds to the system it already runs (its HMS). It covers one patient's whole OPD visit and links three problem statements:

| | Problem | What FHIRFlow does |
|---|---|---|
| **PSID-01** | Long, unpredictable OPD waits | Daily smart queue, wait time from a trained model on the patient's phone, staff-approved rebalancing when a doctor runs late |
| **PSID-02** | Illegible, unsafe prescriptions | Gemini reads the prescription; deterministic rules check it against the patient's real allergies, medicines, age and weight; strict doctor → pharmacist sign-off |
| **PSID-03** | Records stuck in paper files | The doctor asks, the patient approves which reports and for how long; every access is audited; FHIR R4 export |

**Design rule:** *AI reads and summarizes → deterministic rules decide safety and access → clinicians sign off.*

Built for **IDEATHON 2026 (GDG on Campus SKASC)**. Full idea, architecture, progress and roadmap: **[IDEATION_DOC.md](IDEATION_DOC.md)**.

---

## One visit, end to end

```
Check-in (reception / HMS / patient) ─► Token + live wait (WhatsApp)
        ─► Doctor starts consult ─► Visit (Encounter) opens
        ─► Doctor requests records ─► Patient approves on phone
        ─► Doctor prescribes ─► Safety engine (registry allergies, meds, age, weight)
        ─► Pharmacist verifies ─► Dispensed ─► Patient sees status + access log
```

All three modules share **one patient registry**, **one visit record**, **one consent gate** and **one tamper-evident audit trail**.

## Features

**Patient** (`/patient` → *Today's visit*)
- Live token, people ahead, estimated wait, doctor-delay notice; "I'm here" self check-in
- Approve or deny record requests, choosing which reports and for how long; revoke any time
- Prescription status in plain words; full access log, including blocked attempts

**Doctor** (`/doctor` → *OPD consults*)
- Today's queue: call → start consult → complete
- Visit screen: allergies (or "not recorded — ask"), current medicines, weight; consented reports with AI summary and the original file; request access or emergency access
- Prescription entry checked before it reaches the pharmacy; confirm unclear fields

**Reception** (`/opd`)
- Registry search or quick registration, booked slots or walk-ins
- Approve or reject rebalancing proposals; patients are notified on WhatsApp

**Pharmacist** (`/pharmacist`)
- Queue with explained safety flags; verifying with HIGH/CRITICAL flags requires a written justification; dispensing step
- Correcting misread fields re-runs every safety rule and sends the prescription back to the prescriber
- Medicine knowledge base with a four-eyes rule for new entries

**Records** (`/records`) — patient upload and FHIR download; clinician per-patient search and access requests; lab upload of original files.

**Hospital plug-in**
- HMS connector API (`/api/connector/v1`): patients, doctors, check-ins, visit history (JSON or CSV), live queue for display boards
- Per-hospital API keys and module switches (OPD / CONSENT / SAFERX)

## AI & ML

| Component | What | Accuracy / status |
|---|---|---|
| Wait-time model | **Ridge regression**, chosen over RandomForest and gradient boosting by date-split evaluation | Error for patients who waited >5 min **3.85 min vs 5.87 for the old formula**; 94.8% within ±5 min. **Synthetic data.** [Model card](docs/wait_time_model.md) |
| Prescription scanner | Gemini multimodal + validated output + 90% per-field gate + look-alike-name flag | Measured from human corrections (`/api/saferx/scanner-metrics`) and `scripts/eval_rx_scanner.py`; not yet measured on real photos. [Details](docs/rx_scanner.md) |
| Report summaries | Gemini on PII-anonymized text, FTS5 search | Original file always viewable next to the summary |

## Google technologies

| Technology | Default model (env override) | Used for |
|---|---|---|
| Gemini Flash multimodal | `gemini-3.8-flash` (`GEMINI_OCR_MODEL`) | Prescription, report and medicine-label reading with per-field confidence |
| Gemini Flash | `gemini-3.5-flash` (`GEMINI_MODEL`) | 2-sentence report summaries + search keywords |
| Gemini Live API | `gemini-3.1-flash-live-preview` (`GEMINI_LIVE_MODEL`) | Real-time patient voice assistant |
| Cloud Run / Firebase Hosting | — | Deployment target |

Text is PII-anonymized before any Gemini call. Without `GEMINI_API_KEY`, the app runs with rule-based fallbacks.

## Tech stack

FastAPI · LangChain / LangGraph · SQLite (WAL + FTS5) · Next.js 16 · React 19 · Tailwind 4 · Twilio (optional WhatsApp/SMS) · HL7 FHIR R4

## Quickstart

**Prerequisites:** Python 3.10+, Node.js 18+, optionally a Gemini API key.

```bash
# 1. Backend (http://127.0.0.1:5000)
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # macOS/Linux: .venv/bin/pip
.venv/Scripts/python app.py                         # first start takes ~1 minute in dev

# 2. Frontend (http://localhost:3000)
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000/login** and pick a role. In development, demo data is seeded at startup.

**Demo accounts** (password `demo`)

| Role | IDs |
|---|---|
| Patients | `pat001` Robert Johnson (penicillin allergy) · `pat002` Mary Smith (on warfarin) · `pat003`–`pat006` |
| Doctors, hospital A | `doc001`, `doc003`, `doc004`, `doc005`, `doc006` |
| Doctor, hospital B | `doc002` |
| Staff | `recep001` (reception) · `pharm001` (pharmacist) · `lab001` (lab) · `admin001` (admin) |

**5-minute demo**
1. `doc001` → *OPD consults* → start Robert's consult → prescribe *Augmentin 625 Duo* → CRITICAL penicillin allergy from the registry.
2. `pat001` → *Today's visit*: live token, who can see records, prescription status, access log.
3. `recep001` → `/opd` → **+25m Delay** on Dr. Jenkins → approve the rebalance proposal.
4. `doc005` → `/records` → patient `pat004` → **Request access**; then `pat004` approves.
5. `pharm001` → `/pharmacist` → verify with an override justification → dispense.

**Reset the demo** (backs up `data/claims.db` first):
```bash
.venv/Scripts/python scripts/reset_demo_data.py --yes   # then restart the backend
```

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini features | unset → rule-based fallback |
| `FHIRFLOW_ENV` | `production` refuses insecure defaults | `development` |
| `FHIRFLOW_JWT_SECRET` | JWT signing key (32+ chars, **required in production**) | dev key (warning) |
| `FHIRFLOW_CORS_ORIGINS` | Comma-separated frontend URLs allowed to call the API | `http://localhost:3000,http://127.0.0.1:3000` |
| `FHIRFLOW_DEMO_SEED` | Seed demo users/patients/queue | `1` in dev, `0` in production |
| `FHIRFLOW_DEV_CONNECTOR_KEY` | Dev HMS connector key for hospital A | `dev-hosp-a-connector-key` |
| `FHIRFLOW_TZ_OFFSET_MINUTES` | Hospital local time (daily queue reset) | `330` (IST) |
| `FHIRFLOW_DB_PATH`, `FHIRFLOW_UPLOAD_DIR` | Storage locations | `data/claims.db`, `uploads/` |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER` | Real WhatsApp/SMS delivery | unset → logged locally |

> When deploying the frontend separately (e.g. Render, Cloud Run), set `FHIRFLOW_CORS_ORIGINS` on the backend to the frontend's URL, and `NEXT_PUBLIC_API_URL` on the frontend to the backend's URL.

## HMS connector (plug-in)

Authenticate with the `X-Connector-Key` header (admins create keys with `POST /api/admin/connector-keys`).

```bash
curl -X POST http://127.0.0.1:5000/api/connector/v1/checkins \
  -H "X-Connector-Key: dev-hosp-a-connector-key" -H "Content-Type: application/json" \
  -d '{"hms_patient_id": "778", "doctor_id": "doc003"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /patients` | Upsert patients (IDs namespaced per hospital) |
| `POST /doctors` | Upsert doctors on OPD duty |
| `POST /checkins` | Check-in → token + WhatsApp alert |
| `POST /visits`, `POST /visits/csv` | Completed visits → validated learning data |
| `GET /queue` | Live queue + wait estimates |

All paths are under `/api/connector/v1`. Module switches: `PUT /api/admin/modules/{OPD|CONSENT|SAFERX}`.

## Security

- Every `/api` route requires a signed-in user, except login, the wait estimator, medicine search and the connector (which uses its own key).
- Every route is limited by role and hospital: patients see only themselves; doctors see only their own queue, visits and prescriptions.
- Consent decisions are deterministic code, never an LLM.
- The audit log is append-only (enforced by the database) and hash-chained. Admins verify it with `GET /api/records/audit/verify`; patients see their own trail.
- Emergency access needs a written reason, lasts 1 hour, notifies the patient, and an admin reviews it.

## Project layout

```
app.py                     FastAPI app, auth middleware, routers, startup seeding
config.py  auth.py  registry.py          settings · JWT/roles · RBAC + audit chain
routers/   records_router · opd_router · rx_router · clinical_router · connector_router · deps
services/  patient_registry · encounter_service · consent_service · opd_service · wait_model
           rx_safety · medicine_kb · modules · notification_gateway · schema
frontend/src/app/          patient · doctor · opd · records · pharmacist · admin · lab · login
frontend/src/components/fhirflow/   PatientVisitHub · DoctorConsultHub
ml/        generate_dataset.py (synthetic OPD data) · train_wait_model.py (train/compare/select)
ml/data/   generated dataset (git-ignored)
models/    wait_model.joblib + wait_model_card.json (active wait-time model)
eval/rx_scanner/           labelled prescription photos for scripts/eval_rx_scanner.py
scripts/   reset_demo_data.py · eval_rx_scanner.py
tests/     security & consent · SafeRx · OPD, visit & connector · AI wiring
docs/      wait_time_model.md · rx_scanner.md · hospital-os-claims.md (legacy) · pitch/ (deck + PDF)
```

Files at the repository root besides `app.py`, `config.py`, `auth.py`, `registry.py` and `database.py` belong to the legacy Hospital-OS modules (see `docs/hospital-os-claims.md`); they are imported by `app.py`, so they stay where they are.

## Tests

```bash
.venv/Scripts/python -m pytest tests -q     # 19 tests
.venv/Scripts/python ml/generate_dataset.py && .venv/Scripts/python ml/train_wait_model.py   # retrain the wait-time model
```

They cover authentication and role denial, the consent request/approve/revoke flow, file access and the audit trail, registry-driven safety checks, the strict prescription workflow, queue priority and transitions, staff-approved rebalancing, visit linking, the connector and module switches, the wait-time model (predictions grow with the queue, formula fallback), the look-alike drug-name flag, scanner output validation and correction-based scanner accuracy.

## Status

A working prototype: the three modules are connected through one visit. Still pending: ABDM integration, diagnosis and lab orders inside the visit, WhatsApp consent replies, guardian consent, retraining the wait model on real hospital data, measuring the scanner on real photos, a larger licensed medicine database, PostgreSQL and SSO. The prioritized list is in [IDEATION_DOC.md §11](IDEATION_DOC.md#11-pending-work).

## Also in this repository

The earlier **Hospital-OS** modules (insurance-claims LangGraph pipeline, Gemini Live claim outreach, surgery/OT readiness, Agentic Studio) are still included and now also require login. See [docs/hospital-os-claims.md](docs/hospital-os-claims.md).
