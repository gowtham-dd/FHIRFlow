# FHIRFlow 2.0 — Ideation & Architecture Document (IDEATHON 2026)

**Unified Outpatient Visit & Medication Safety OS** covering:
- **PSID-01:** Smart OPD Queue Intelligence Platform (OPD Tokens, Wait-Time Prediction & Late-Doctor Rebalancing)
- **PSID-02:** SafeRx — Multimodal Prescription Digitizer & Deterministic Drug Safety Guard

---

## 1. Executive Summary & Core Thesis
In Indian clinics and hospitals, **OPD Queue delays (PSID-01)** and **illegible/unsafe prescriptions (PSID-02)** happen back-to-back during the *same* patient visit. Building disconnected point-tools fails because staff won't switch apps and patient context breaks between check-in and pharmacy dispensing.

**FHIRFlow 2.0** unifies both on **one shared Security, Encounter, Audit, and Admin Code Mode Spine** inside FastAPI + Next.js + Google Gemini:
1. **Before & During Visit (PSID-01 — Smart OPD Queue Intelligence Platform):** Plugin-based OPD queue management with **two deployment modes** (Mode A: lightweight HMS integration plugin via `X-Connector-Key`; Mode B: standalone OPD UI), a **continuous ETL pipeline** (`opd_etl_records` + `models/wait_model.joblib` with baseline fallback), live wait-time prediction, rule-gated walk-in rebalancing, and SMS/WhatsApp patient alerts.
2. **After Consultation (PSID-02 — SafeRx):** LangChain + LangGraph pipeline using **Gemini `gemini-3.8-flash` multimodal** for per-field extraction (90% per-field confidence threshold), a **137-entry Universal Medicine Knowledge Base** with controlled `PENDING_VERIFICATION` → Pharmacist `VERIFIED` contributions, inline OCR editing, deterministic safety rules (interactions, duplicate ingredients, allergies, pediatric/weight/missing-weight), and FHIR R4 (`MedicationRequest`, `Medication`, `Task`, `AuditEvent`) provenance.
3. **Interactive Guided Tour (`/demo`) & Admin Code Mode:** A single-patient animated walkthrough (`Aarav Sharma · pat001`) showing every click and API side effect live, plus a **Code Mode** dispatcher inside the Admin Chatbot mapped to all platform CRUD APIs.

---

## 2. Stakeholder Value
- **Hospital & Admin:** Cuts OPD walk-outs via live wait-time visibility + auto-rebalancing; controls the entire hospital from **Admin Code Mode** with real JWT RBAC (`auth.py`, `registry.py`) and an immutable `fhir_audit_events` trail.
- **Doctor:** Confirms unclear low-confidence (`< 0.90`) prescription fields inline and manages consultations with fewer waiting-room interruptions.
- **Patient:** Receives live token & WhatsApp/SMS turn/reassignment alerts (`services/notification_gateway.py`) and safe, readable digital prescriptions.
- **Pharmacist & OPD Desk:** OPD Desk manages booked/walk-in tokens and late-doctor rebalancing (`/opd`); Pharmacist verifies flagged interactions, allergies, and new medicine submissions (`/pharmacist`).

---

## 3. Google Technologies Used (GDG SKASC Ideathon 2026 Requirement)
- **Gemini `gemini-3.8-flash` Vision (Multimodal):** Extracts structured prescription line items with per-field confidence and medicine packaging label details via LangChain + LangGraph (PSID-02).
- **Gemini (`gemini-3.5-flash`):** Powers the Admin Chatbot & Code Mode tool-calling dispatcher (`studio_agent.py`).
- **Gemini Live API (`gemini-3.1-flash-live-preview`):** Real-time patient voice assistant (`voice_live.py`).
- **Google Cloud Run / Firebase Hosting:** Containerized FastAPI + Next.js deployment target.

---

## 4. Implemented Architecture & Key Files
- **Security & Clinical Spine:** `config.py` (WAL SQLite), `auth.py` (HS256 JWT + PBKDF2-SHA256 `users`), `registry.py` (RBAC + `fhir_audit_events`), `routers/clinical_router.py`, `routers/connector_router.py`.
- **PSID-01 (Smart OPD Queue Intelligence):** `services/opd_service.py`, `services/wait_model.py`, `services/notification_gateway.py`, `routers/opd_router.py`, `frontend/src/app/opd/page.tsx`.
- **PSID-02 (SafeRx Digitizer & Safety):** `services/rx_safety.py`, `services/medicine_kb.py`, `routers/rx_router.py`, `frontend/src/app/pharmacist/page.tsx`.
- **Guided Tour & Admin Code Mode:** `frontend/src/app/demo/page.tsx`, `studio_agent.py`, `frontend/src/components/AgenticStudio.tsx`.
