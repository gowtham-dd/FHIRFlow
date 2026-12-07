# FHIRFlow 2.0 — Ideation, Architecture & Progress (IDEATHON 2026)

**A plug-in Clinical Visit OS** that a hospital adds to the system it already runs, covering one patient's whole OPD visit:

- **PSID-01:** Smart OPD Queue Manager with Wait-Time Prediction
- **PSID-02:** Prescription Digitizer with Drug Interaction Checker (SafeRx)
- **PSID-03:** Consent-Based Patient Record Exchange

> **Status (5 Dec 2026):** working prototype. The three modules are connected through one patient registry and one visit (`Encounter`). 19 backend tests pass. The wait-time model is trained and wired in ([model card](docs/wait_time_model.md)). See [Section 10](#10-progress-tracker) for what is done and [Section 11](#11-pending-work) for what is pending.

---

## 1. Core Thesis

In Indian OPDs, **queue delays (PSID-01)**, **paper-file record silos (PSID-03)** and **illegible or unsafe prescriptions (PSID-02)** happen one after another in the *same* visit. Three separate apps fail: staff won't switch tools and the patient's identity breaks between them.

FHIRFlow puts all three on **one shared spine**: one patient registry, one visit record, one consent gate, one audit trail, FHIR R4 output.

**Design rule:** *AI reads and summarizes → deterministic rules decide safety and access → clinicians sign off.* Gemini never makes a clinical or consent decision.

---

## 2. How One Visit Flows

```
Reception / HMS check-in ──► Token + live wait (WhatsApp) ──► Doctor starts consult
        │                                                         │
        │                                            Visit (Encounter) opens
        │                                                         │
        │                     Doctor requests record access ◄─────┤
        │                     Patient approves on phone           │
        │                     (which reports, how long)           │
        │                                                         ▼
        │                     Consented reports + originals ──► Doctor writes Rx
        │                                                         │
        │                     Safety engine uses the patient's    │
        │                     registry allergies, meds, age, weight
        │                                                         ▼
        └──► Late doctor? Staff approve a rebalance      Pharmacist verifies ──► Dispensed
                                                                  │
                         Patient sees status + full access log ◄──┘
```

| Step | Who | Screen |
|---|---|---|
| Check in (registered patient, booked slot or walk-in) | Receptionist / HMS connector / patient | `/opd`, patient "Today's visit" |
| Live token, people ahead, wait, delay note | Patient | `/patient` → Today's visit |
| Call → start consult (opens the visit) → complete | Doctor | `/doctor` → OPD consults |
| Request access → approve / deny / revoke | Doctor → Patient | `/doctor`, `/patient`, `/records` |
| Write prescription, linked to the visit | Doctor | `/doctor` visit panel |
| Confirm unclear fields / verify / dispense | Prescriber / Pharmacist | `/doctor`, `/pharmacist` |
| Rebalance when a doctor is late | Receptionist approves | `/opd` |

---

## 3. Stakeholder Value

- **Patient:** live token and wait on phone + WhatsApp; decides who sees which reports and for how long; revokes any time; sees every access, including blocked attempts; sees prescription status in plain words.
- **Doctor:** one visit screen with the patient's allergies, medicines, age and weight, consented reports (AI summary + original file) and a prescription that is safety-checked before it leaves.
- **Pharmacist:** a queue with explained flags; overriding a HIGH/CRITICAL flag needs a written justification; corrections re-run all safety rules.
- **Reception:** registry search or quick registration, booked-slot priority, staff-approved rebalancing.
- **Hospital admin:** plug-in connector to the existing HMS, module on/off switches, tamper-evident audit trail, emergency-access review.

---

## 4. Google Technologies Used

| Technology | Model (configurable) | Role |
|---|---|---|
| Gemini Flash multimodal | `gemini-3.8-flash` (`GEMINI_OCR_MODEL`) | Reads handwritten prescriptions with per-field confidence; reads scanned reports; reads medicine packaging labels |
| Gemini Flash text | `gemini-3.5-flash` (`GEMINI_MODEL`) | 2-sentence clinical summaries + search keywords for every report |
| Gemini Live API | `gemini-3.1-flash-live-preview` (`GEMINI_LIVE_MODEL`) | Real-time patient voice assistant (`voice_live.py`) |
| Cloud Run + Firebase Hosting | — | Deployment target: FastAPI engine + Next.js portals |

Guardrails on every Gemini call: PII is anonymized before sending (`PIIAnonymizer`), inputs pass `ATSGuardrails`, and no decision is delegated to the model. Without `GEMINI_API_KEY` the app falls back to rule-based output.

---

## 5. Architecture & Key Files

| Layer | Files |
|---|---|
| Config & security | `config.py` (env, CORS, IST clock, demo/prod switches), `auth.py` (HS256 JWT, `require_role`, demo identities), `app.py` (secure-by-default `/api` auth middleware) |
| Shared clinical spine | `services/patient_registry.py`, `services/encounter_service.py`, `services/schema.py` (migrations), `registry.py` (RBAC + hash-chained `fhir_audit_events`), `services/modules.py`, `routers/clinical_router.py`, `routers/deps.py` |
| PSID-01 OPD | `services/opd_service.py`, `routers/opd_router.py`, `services/notification_gateway.py` (Twilio WhatsApp/SMS or local log), `frontend/src/app/opd/page.tsx` |
| PSID-02 SafeRx | `services/rx_safety.py` (LangGraph pipeline + safety engine + workflow), `services/medicine_kb.py`, `routers/rx_router.py`, `frontend/src/app/pharmacist/page.tsx` |
| PSID-03 Records | `services/consent_service.py`, `routers/records_router.py`, `frontend/src/app/records/page.tsx` |
| Plug-in connector | `routers/connector_router.py` (`/api/connector/v1/*`, `X-Connector-Key`) |
| Portals | `frontend/src/components/fhirflow/PatientVisitHub.tsx`, `DoctorConsultHub.tsx`, `frontend/src/lib/fhirflow.ts` |
| Tests | `tests/test_security_and_consent.py`, `tests/test_rx_safety.py`, `tests/test_opd_queue.py` |
| Ops | `scripts/reset_demo_data.py` (backs up the DB, then clears demo tables) |

Stack: FastAPI · LangChain/LangGraph · SQLite (WAL, FTS5) · Next.js 16 · Tailwind.

---

## 6. PSID-01 — Smart OPD Queue

- **Daily, per-hospital queues.** Tokens reset each local (IST) day; numbering per department per day; one active token per patient per doctor.
- **Registered patients only.** Name and phone come from the registry, not free text.
- **Booked slots are honoured.** A booked patient who arrives within 15 minutes of the slot is served by slot time; walk-ins by arrival.
- **Wait estimate** = max(**trained model** for the people ahead, time left for the patient now with the doctor) + the doctor's reported delay.
  - **Model: Ridge regression**, chosen over RandomForest and gradient boosting by held-out evaluation on **synthetic** OPD data (40,973 visits, 313 days, split by date). Error for patients who waited >5 min: **3.85 min vs 5.87 for the old formula (−34%)**; 94.8% of estimates within ±5 min; best on 3 of 3 later test periods.
  - **Why Ridge:** most accurate on real waits once information leaks were removed; keeps working for queues longer than any seen in training (tree models can't); explainable; 4 KB. Full details: [docs/wait_time_model.md](docs/wait_time_model.md).
  - Falls back to the original formula if the model file is missing. Retrain with `python ml/train_wait_model.py`.
- **Strict status flow:** `WAITING → CALLED → IN_CONSULTATION → COMPLETED` (or `NO_SHOW`). Starting a consult opens the visit; completing closes it.
- **Real learning data.** Completed visits record the *actual* wait (start − check-in) and consult time; the HMS connector loads historical visits after validating them.
- **Late-doctor rebalancing needs staff approval.** Above the delay threshold (15 min), FHIRFlow proposes moving walk-ins from the back of the queue to the least-loaded on-time doctor in the same department, only while it shortens their wait. Reception approves or rejects; moved patients are notified.
- **Privacy:** only staff see the hospital queue; patients see only their own token and position.

## 7. PSID-02 — SafeRx

- **Gemini reads, rules decide.** Extraction gives per-field confidence; any field below **90%** goes to `PRESCRIBER_CONFIRMATION_REQUIRED`. Gemini's JSON is validated (missing confidence = 0%), and an unreadable photo or missing API key returns an error instead of inventing a placeholder drug.
- **Look-alike drug names:** a name that only *approximately* matches the catalogue raises `FUZZY_NAME_MATCH`, and the prescriber must confirm it.
- **Scanner accuracy is measured:** every human correction of a scanned field is stored; `/api/saferx/scanner-metrics` reports per-field accuracy and how often the 90% gate let a wrong field through. `scripts/eval_rx_scanner.py` evaluates a labelled photo set ([docs/rx_scanner.md](docs/rx_scanner.md)). Doctors can scan a paper prescription from inside the visit.
- **Patient context comes from the registry:** age (from date of birth), weight, allergies and current medicines. There are no silent defaults; missing data raises a flag:
  - `MISSING_PATIENT_AGE`, `MISSING_PATIENT_WEIGHT` (children and elderly)
  - `ALLERGY_STATUS_UNKNOWN` when allergies were never recorded ("never asked" is not "no allergies")
- **Safety rules:** drug–drug interactions, duplicate active ingredients, allergies including **drug classes** (penicillin, cephalosporin, sulfa, NSAID, macrolide, fluoroquinolone, statin), pediatric contraindications, daily dose limits (weight-based for children).
- **Strict workflow (no backdoors):**

| From | Action | Who | To |
|---|---|---|---|
| `PRESCRIBER_CONFIRMATION_REQUIRED` | Confirm | **Prescribing doctor only** | `NEEDS_PHARMACIST_REVIEW` / `REVIEW_READY` |
| `NEEDS_PHARMACIST_REVIEW` / `REVIEW_READY` | Verify (justification required if HIGH/CRITICAL) | Pharmacist | `PHARMACIST_VERIFIED` |
| `PHARMACIST_VERIFIED` | Dispense | Pharmacist | `DISPENSED` |
| any non-final | Reject (reason required) | Prescriber / pharmacist / admin | `REJECTED` (final) |

- **Corrections (`/amend`) re-run every safety rule.** A pharmacist's correction sends the prescription back to the prescriber to confirm.
- A pharmacist entering a paper prescription must name a doctor registered at the hospital. Patients cannot create prescriptions.
- **Medicine knowledge base:** 137 Indian brand/strength entries, 42 dosage rules, 21 interaction pairs. New medicines stay `PENDING_VERIFICATION` until a **different** pharmacist or admin verifies them (four-eyes rule).
- FHIR R4 Bundle: `Medication`, `MedicationRequest` (with requester and visit), `Task`.

## 8. PSID-03 — Consent-Based Record Exchange

- **Request → approve flow.** The doctor requests access from the visit screen; the patient gets a WhatsApp alert and approves or denies in the app, choosing which reports and for how long (1 hour to 7 days).
- **Consent gate (deterministic):** access requires an `ACTIVE`, unexpired consent whose grantee **and role** match the requester and whose scope covers the report. Patients and the uploader of a report also have access. Grantees must be real clinical staff.
- **Original files are stored** and served only through the consent gate.
- **Searches are per patient.** One audited `RECORD_SEARCH` event per search, not a fake `DENIED` event for every hidden report.
- **Emergency access:** a doctor gives a written reason (15+ characters); access lasts 1 hour, the patient is notified, and an admin reviews it (justified or not; "not justified" revokes it).
- **FHIR export:** `Patient`, consented `DiagnosticReport`s, `Consent`, and (for the patient or an admin) `AuditEvent`.
- AI summaries are made from PII-anonymized text and indexed in SQLite FTS5.

## 9. Plug-in Model & Security Spine

**Add FHIRFlow to an existing hospital in 3 steps**

1. **Deploy:** one FastAPI container (Cloud Run or on-premises) + Next.js portals.
2. **Connect:** the admin creates a connector key; the HMS calls:

| Endpoint | Purpose |
|---|---|
| `POST /api/connector/v1/patients` | Upsert patients (HMS IDs namespaced per hospital, e.g. `hosp_a-778`) |
| `POST /api/connector/v1/doctors` | Upsert doctors on OPD duty |
| `POST /api/connector/v1/checkins` | HMS check-in → FHIRFlow token + WhatsApp alert |
| `POST /api/connector/v1/visits` / `visits/csv` | Completed visits → validated learning data (rejects are reported per row) |
| `GET /api/connector/v1/queue` | Live queue + wait estimates for HMS display boards |

3. **Switch on modules:** `PUT /api/admin/modules/{OPD|CONSENT|SAFERX}` per hospital; a module that is off returns 403.

**Security spine**

- Every `/api` route needs a valid JWT except a short public list (login, demo users, wait estimator, medicine search, connector with its own key).
- Role- and hospital-scoped access on every route (patients see only themselves; doctors only their own queue, visits and prescriptions).
- CORS limited to the app's own addresses. In production the server refuses to start with the default JWT secret, and demo accounts and seed data are off.
- **Tamper-evident audit:** `fhir_audit_events` is append-only (database triggers block UPDATE/DELETE) and hash-chained; admins can verify it with `GET /api/records/audit/verify`. Events carry `patient_id` and `tenant_id`, so each patient sees exactly their own trail.

---

## 10. Progress Tracker

### Done

| Area | Item |
|---|---|
| Spine | Single patient registry used by all modules; consistent demo identities |
| Spine | Visit (`Encounter`) linking token → consent → prescription |
| Spine | Secure-by-default API, role and hospital scoping, restricted CORS, production guards |
| Spine | Hash-chained, append-only audit log with per-patient view and verify endpoint |
| PSID-01 | Daily per-hospital queue, booked-slot priority, strict status flow, real wait capture |
| PSID-01 | Staff-approved rebalancing proposals; patient-only token view; doctor directory |
| PSID-02 | Registry-driven patient context; unknown-data flags; allergy classes |
| PSID-02 | Strict workflow, amend with re-check, override justification, dispensing, four-eyes KB rule |
| PSID-03 | Access request/approve flow, original file storage, per-patient search, emergency access + review, full FHIR bundle |
| Plug-in | HMS connector (JSON + CSV), per-hospital API keys, module switches |
| Portals | Patient "Today's visit" and Doctor "OPD consults" screens; reworked `/opd`, `/records`, `/pharmacist` |
| PSID-01 | **Trained wait-time model (Ridge) wired in**, with leakage-free inputs, date-based evaluation, model card, formula fallback |
| PSID-02 | Look-alike drug-name flag, validated scanner output, no fake fallback, correction-based accuracy metrics, evaluation script, scan button in the visit |
| Quality | 19 backend tests covering security, consent, SafeRx workflow, queue, visit linking, connector, wait model and scanner wiring |
| Pitch | Ideathon deck and PDF (`docs/pitch/IDEATHON-2026-FHIRFlow.pptx` / `.pdf`) |

### Partly done

| Item | What's missing |
|---|---|
| Wait-time model | Trained on **synthetic** data only; needs a real hospital's history before claiming real-world accuracy; retraining is manual |
| Prescription scanner | Accuracy not yet measured (no labelled photos, no API key in this environment); photos are not redacted before Gemini |
| Late-doctor detection | Reported manually; not linked to rosters or doctor check-in |
| Cross-hospital exchange | Consent works across hospitals in one deployment; ABHA lookup exists but isn't part of the flow |
| Admin tools | Emergency review, module switches, connector keys and audit verify exist as APIs only (no screens) |
| Localization | New patient screens are English only |

---

## 11. Pending Work

### P1 — idea and pitch (before judging)

1. **Reposition PSID-03 around ABDM.** Position FHIRFlow as the plug-in that makes a hospital ABDM-ready (HIP/HIU), not a replacement for ABDM's consent manager.
2. **Evidence:** add 2–3 published figures on Indian OPD waits and prescription errors; run a small OCR test (20–30 real prescriptions) and report per-field accuracy and how often prescriptions go back to the doctor.
3. **Clean up scope:** the README and backend title still describe the old claims/surgery product.

### P2 — complete the visit workflow

| # | Item | Why |
|---|---|---|
| 1 | Diagnosis and notes in the visit | Prescriptions have no stated reason; there is no visit summary |
| 2 | Lab orders from the visit, results linked back | The "order test → result → doctor" loop is missing |
| 3 | Doctor inbox for pending confirmations | A pharmacist's correction can sit unnoticed |
| 4 | WhatsApp "reply YES" consent + OTP/ABHA login | Approval currently needs the web app; logins are demo passwords |
| 5 | Guardian / caregiver consent | Children and dependent elderly patients can't consent |
| 6 | Verifiable QR prescription | Patients who buy medicines outside can't prove the prescription |
| 7 | Queues beyond the doctor (registration, billing, lab, pharmacy) | Most real OPD waiting happens there |
| 8 | Self check-in (QR/kiosk), token display board, slot reminders | Front-desk load, fewer no-shows |
| 9 | Patient opt-out of reassignment; rebalancing across departments | Patient choice and flexibility |
| 10 | Admin screens for the APIs listed above; Hindi and Tamil for the new screens | Usability |

### P3 — production readiness

- PostgreSQL, backups, encrypted file storage with virus scanning, and per-hospital ID namespaces for doctors and patients.
- Identity provider / SSO, OTP login, login rate limiting, token revocation, no tokens in `localStorage`.
- ABDM integration (HIP/HIU, consent artefacts via the gateway); FHIR validated against NRCeS/ABDM profiles; HL7v2/FHIR-based connector option.
- **Medicine knowledge base coverage:** a licensed or CDSCO-sourced interaction and dosing database, per-dose limits, and a maintenance owner.
- Regulatory: SaMD assessment under India's Medical Devices Rules; DPDP Act compliance (notices, retention, erasure, breach process, WhatsApp opt-in, Gemini data residency).
- Retrain the wait-time model on real hospital data; scheduled retraining with automatic promotion; a shared starting model for new hospitals (cold start).
- Scanner: labelled evaluation set, redacting names and phones from photos before Gemini, Gemini structured output.
- Real-time push instead of 5-second polling; frontend and end-to-end tests in CI.

---

## 12. Known Limitations (be ready for these questions)

- The medicine KB is small, so "no known interaction" usually means "not in our database".
- OCR accuracy on Indian handwriting and the calibration of Gemini's confidence scores are untested (the measurement tools now exist).
- The wait-time model's accuracy comes from synthetic data.
- Consent exchange is not yet interoperable with ABDM.
- Demo data and demo passwords are on in development (`FHIRFLOW_DEMO_SEED`).

---

## 13. Run & Demo

```bash
# Backend (port 5000) — first start takes ~1 min in dev
.venv/Scripts/python.exe app.py
# Frontend (port 3000)
cd frontend && npm run dev
# Tests
.venv/Scripts/python.exe -m pytest tests -q
# Retrain the wait-time model (writes models/wait_model.joblib + card)
.venv/Scripts/python.exe ml/generate_dataset.py   # synthetic data (only needed once)
.venv/Scripts/python.exe ml/train_wait_model.py
# Fresh demo data (backs up data/claims.db first), then restart the backend
.venv/Scripts/python.exe scripts/reset_demo_data.py --yes
```

Demo accounts (password `demo`): patients `pat001`–`pat006` · doctors `doc001`, `doc003`, `doc004`, `doc005`, `doc006` (hospital A), `doc002` (hospital B) · `recep001` · `pharm001` · `lab001` · `admin001`. Development connector key: `dev-hosp-a-connector-key`.

**5-minute demo path:**
1. `/doctor` (doc001): start Robert's consult; prescribe Augmentin → CRITICAL penicillin allergy from the registry.
2. `/patient` (pat001): live token, consents, prescription status, access log.
3. `/opd` (recep001): "+25m Delay" on Dr. Jenkins → approve the rebalance proposal.
4. `/records` (doc005): request access to `pat004` → `/patient` (pat004): approve.
5. `/pharmacist` (pharm001): verify with an override justification → dispense.

Key environment variables: `GEMINI_API_KEY`, `FHIRFLOW_JWT_SECRET`, `FHIRFLOW_ENV=production`, `FHIRFLOW_CORS_ORIGINS`, `FHIRFLOW_DEMO_SEED`, `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` / `TWILIO_FROM_NUMBER`.
