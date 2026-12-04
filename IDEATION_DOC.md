# FHIRFlow 2.0 — Ideation & Architecture Document (IDEATHON 2026)

**Unified Clinical Visit & Consent OS** covering:
- **PSID-01:** Smart OPD Queue Manager with Wait-Time Prediction
- **PSID-02:** Prescription Digitizer with Drug Interaction Checker
- **PSID-03:** Consent-Based Patient Record Exchange

---

## 1. Executive Summary & Core Thesis
In Indian clinics and hospitals, **OPD Queue delays (PSID-01)**, **paper-file record silos (PSID-03)**, and **illegible/unsafe prescriptions (PSID-02)** happen sequentially during the *same* patient visit. Building three disconnected apps fails because staff won't switch tools and patient identity breaks across them.

**FHIRFlow 2.0** unifies all three on **one shared Security, Consent, Audit, and Event Spine** inside the existing FastAPI + Next.js + Google Gemini platform:
1. **Before Consultation (PSID-01 — Smart OPD Queue Intelligence Platform):** Plugin-based OPD queue management with **two deployment modes** (Mode A: lightweight HMS integration plugin; Mode B: standalone OPD UI), a **continuous ETL pipeline** (Extract → Transform → Load → Predict → Learn → Validated Retrain → Deploy), live wait-time & consultation-duration prediction, rule-gated walk-in rebalancing, and SMS/WhatsApp patient alerts.
2. **During Consultation (PSID-03):** Patient-controlled, time-limited, report-specific consent; auto-generated 2-sentence clinical summaries searchable via FTS5; FHIR R4 Bundle export; and immutable `AuditEvent` logging.
3. **After Consultation (PSID-02 — SafeRx):** LangChain + LangGraph pipeline using **Gemini `gemini-3.8-flash` multimodal** for per-field extraction (90% per-field confidence threshold), a **Universal Medicine Knowledge Base** with controlled `PENDING_VERIFICATION` → Pharmacist `VERIFIED` contributions, deterministic safety rules (interactions, duplicate ingredients, allergies, age/weight/missing weight), and FHIR R4 (`MedicationRequest`, `Medication`, `Task`, `AuditEvent`) provenance.

---

## 2. Stakeholder Value (Hospital, Admin, Doctor, Patient, Lab, Pharmacist)
- **Hospital & Admin:** Cuts OPD walk-outs via live wait-time visibility + auto-rebalancing; enforces real JWT RBAC (`auth.py`, `registry.py`) and produces an immutable `fhir_audit_events` compliance trail.
- **Doctor:** Searches consented patient reports by short AI summaries in seconds (`GET /api/reports/search`), avoids waiting-room interruptions, and gets deterministic dosage/interaction safety alerts.
- **Patient:** Receives live token & WhatsApp/SMS updates (`services/notification_gateway.py`), grants/revokes time-limited report access (`POST /api/consents`), and inspects who accessed their records (`GET /api/records/audit`).
- **Lab Tech & Pharmacist:** Lab Tech uploads reports that auto-summarize and index; Doctor confirms low-confidence (`< 0.90`) prescription fields and Pharmacist verifies flagged interactions, allergies, and new medicine submissions (`/pharmacist`).

---

## 3. Product & Service Model
- **B2B SaaS Tiers:** Clinic Starter (OPD + Rx Safety), Hospital Growth (+ Consent Exchange + Lab Portal), Enterprise/District Network (+ FHIR R4 API + Claims/Pre-Op).
- **API-as-a-Service (PaaS):** Existing HMS platforms can integrate Consent (`/api/consents`, `/api/fhir/Patient/{id}/$everything`), Rx Safety (`/api/prescriptions/digitize`), and Wait-Time Prediction (`/api/opd/predict-wait`) without replacing their billing system.

---

## 4. Google Technologies Used (GDG SKASC Ideathon 2026 Requirement)
- **Google Gemini (`gemini-3.5-flash`):** Generates concise 2-sentence clinical summaries + search keywords for uploaded reports (PSID-03).
- **Gemini `gemini-3.8-flash` Vision (Multimodal):** Extracts structured prescription line items with per-field confidence and medicine packaging label details via LangChain + LangGraph (PSID-02).
- **Gemini Live API (`gemini-3.1-flash-live-preview`):** Real-time patient voice assistant (`voice_live.py`).
- **Google Cloud Run / Firebase Hosting:** Containerized FastAPI + Next.js deployment target.

---

## 5. Implemented Architecture & Key Files
- **Security & DB Spine:** `config.py` (WAL-mode SQLite), `auth.py` (HS256 JWT + `require_role` `Depends`), `registry.py` (fixed RBAC matrix + `fhir_audit_events`), `routers/auth_router.py`.
- **PSID-03 (Record Exchange):** `services/consent_service.py`, `routers/records_router.py`, `frontend/src/app/records/page.tsx`.
- **PSID-02 (SafeRx Digitizer & Safety):** `services/rx_safety.py` (LangGraph + Gemini `gemini-3.8-flash` + ATS Guardrails + PII Anonymizer), `services/medicine_kb.py` (Universal Medicine KB + controlled contribution queue), `routers/rx_router.py`, `frontend/src/app/pharmacist/page.tsx`.
- **PSID-01 (Smart OPD Queue Intelligence):** `services/opd_service.py` (synthetic-telemetry Ridge regressor + late-doctor rebalancing), `services/notification_gateway.py`, `routers/opd_router.py`, `frontend/src/app/opd/page.tsx`.
- **Automated Verification:** `tests/test_security_and_consent.py`, `tests/test_rx_safety.py`, `tests/test_opd_queue.py`.

---

## 6. Deep-Dive: PSID-01 — Smart OPD Queue Intelligence Platform
- **Two Integration Modes:**
  - **Mode A (Existing HMS Hospitals):** `Hospital HMS → Integration Plugin (API/CSV/DB connector) → OPD Intelligence Engine` — adds queue intelligence without replacing existing billing/HMS software.
  - **Mode B (Clinics Without HMS):** `Standalone OPD UI → OPD Intelligence Engine` — provides token generation, live staff dashboard, and patient alerts directly.
- **Continuous ETL & Controlled Learning Loop:**
  1. **Extract & Transform:** Continuously ingests OPD events (`arrival_time`, `service_start`, `service_end`, `service_type`, `doctor_id`, `department`) and computes actual waiting times, consultation durations, arrival hour/day, and peak-hour load.
  2. **Load & Predict:** Stores validated events in each hospital's isolated dataset while the currently approved model serves live wait-time predictions.
  3. **Learn, Retrain & Deploy:** Completed consultations enrich the hospital-specific training set; periodic threshold-based retraining evaluates the candidate model on validation data and promotes it **only if validation error improves** (preventing unstable real-time weight drift).
- **Intelligent Queue Optimization:** Detects overloaded queues and recommends/executes eligible `WALK_IN` patient reassignment to available doctors in the same department (subject to hospital rules and staff approval), notifying patients immediately via SMS/WhatsApp.

---

## 7. Deep-Dive: PSID-02 — SafeRx (Multimodal Rx Digitizer & Deterministic Drug Safety Guard)
- **Strict Separation of Concerns:** Gemini `gemini-3.8-flash` (via LangChain + LangGraph) extracts structured line items and per-field confidence signals; **never** makes clinical safety decisions or silently guesses unclear handwriting.
- **90% Per-Field Confidence Gate:** Evaluates `drug_name`, `strength`, `dose`, `route`, `frequency`, and `duration` individually. Any field `< 0.90` routes to `PRESCRIBER_CONFIRMATION_REQUIRED` (Doctor/Prescriber confirmation) rather than hiding behind an average line score.
- **Universal Medicine Knowledge Base (`services/medicine_kb.py`):**
  - Seeded with **137 verified Indian brand/formulation entries**, **42 dosage rules**, and **21 interaction pairs**, separating canonical generics, brands, strengths, and formulations (`Dolo 650` Tablet ≠ `Dolo 500` Tablet ≠ `Dolo Syrup`).
  - **Controlled Contribution Workflow:** Users can submit new medicines (with optional Gemini packaging label extraction via `/api/medicines/extract-label`) as `PENDING_VERIFICATION`, which stay excluded from clinical resolution until a **Pharmacist or Admin** verifies and publishes them (`medicine_change_log` + `AuditEvent`).
  - **Inline OCR Correction Editor:** Doctors and Pharmacists can edit misread fields directly in `/pharmacist` before confirming or verifying.
- **Deterministic Safety Engine (`services/rx_safety.py`):**
  - Checks **drug–drug interactions** (distinguishing `INTERACTION_FOUND`, `NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE`, and `INTERACTION_DATA_UNAVAILABLE`), **duplicate active ingredients**, **patient allergies**, **pediatric/weight limits**, and **missing patient weight**.
  - Generates **FHIR R4 Bundles** (`MedicationRequest`, `Medication`, `Task`) with `kb_version` and full `AuditEvent` provenance. SafeRx supports professional sign-off and never auto-authorizes dispensing.

---

## 8. Deep-Dive: PSID-03 — Consent-Based Patient Record Exchange
- **Role-Separated Workflow:** `LAB_TECH` and `PATIENT` upload lab/imaging/discharge reports (PDF, image, or text); `PATIENT` controls time-limited, report-scoped access; `DOCTOR` searches and inspects only consented records.
- **Privacy-First Auto-Summarization:**
  - Scanned report images are read via **Gemini `gemini-3.8-flash` multimodal**, and text is scrubbed through **`PIIAnonymizer` + `ATSGuardrails`** before generating a concise **2-sentence clinical summary + keywords**.
  - Summaries are indexed in SQLite **FTS5 (`reports_fts`)** for instant keyword search (`GET /api/reports/search`).
- **Deterministic Consent Gate & Audit Trail:**
  - `check_access()` strictly enforces `status == 'ACTIVE'`, `expires_at > now`, and `report_id` scope—never delegated to an LLM.
  - Every upload, consent grant, revocation, allowed read (`SUCCESS`), and blocked read (`DENIED`) is recorded in `fhir_audit_events`, with full **FHIR R4 `Bundle` (`DiagnosticReport`, `AuditEvent`)** export and an interactive report/FHIR viewer on `/records`.

