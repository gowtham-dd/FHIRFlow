'use client';

import { authFetch } from './auth';

/* ── Types shared by the visit / consent / prescription screens ───────────────── */
export interface RegistryPatient {
  id: string;
  tenant_id: string;
  name: string;
  first_name: string;
  last_name: string;
  date_of_birth?: string | null;
  age?: number | null;
  gender?: string | null;
  phone?: string | null;
  weight_kg?: number | null;
  allergies: string[];
  allergies_recorded: boolean;
  current_meds: string[];
  abha_id?: string | null;
}

export interface OpdToken {
  id: string;
  token_number: string;
  patient_id: string;
  patient_name: string;
  doctor_id: string;
  department: string;
  visit_type: 'BOOKED' | 'WALK_IN';
  scheduled_time?: string | null;
  status: string;
  predicted_wait_mins: number;
  check_in_time: string;
  started_at?: string | null;
  encounter_id?: string | null;
  reassigned_from_doctor_id?: string | null;
}

export interface MyToken {
  id: string;
  token_number: string;
  status: string;
  doctor_id: string;
  doctor_name: string;
  doctor_delay_mins: number;
  department: string;
  visit_type: string;
  scheduled_time?: string | null;
  people_ahead: number | null;
  predicted_wait_mins: number;
  reassigned_from_doctor_id?: string | null;
}

export interface OpdDoctor {
  doctor_id: string;
  doctor_name: string;
  department: string;
  available: number | boolean;
  delay_mins: number;
  avg_consult_mins?: number;
}

export interface Consent {
  id: string;
  patient_id: string;
  grantee_id: string;
  grantee_name: string;
  grantee_role: string;
  report_ids: string[];
  purpose: string;
  consent_type: 'STANDARD' | 'EMERGENCY';
  reason?: string | null;
  status: string;
  expires_at: string;
  created_at: string;
}

export interface AccessRequest {
  id: string;
  patient_id: string;
  requester_id: string;
  requester_name?: string;
  requester_role: string;
  encounter_id?: string | null;
  purpose: string;
  duration_hours: number;
  status: string;
  created_at: string;
}

export interface ReportSummary {
  id: string;
  patient_id: string;
  report_type: string;
  title: string;
  ai_summary: string;
  keywords?: string;
  has_file: boolean;
  consent_id?: string;
  created_at: string;
}

export interface RxItem {
  drug_name: string;
  strength?: string;
  dose?: string;
  route?: string;
  frequency?: string;
  frequency_per_day?: number;
  duration_days?: number;
  matched_medicine?: { brand_name: string; generic_name: string; strength: string } | null;
  uncertain_fields?: string[];
  field_confidence?: Record<string, number>;
}

export interface SafetyFlag {
  type: string;
  severity: string;
  drug: string;
  detail: string;
}

export interface Prescription {
  id: string;
  patient_id: string;
  doctor_id: string;
  encounter_id?: string | null;
  patient_age?: number | null;
  patient_weight_kg?: number | null;
  patient_allergies: string[];
  items: RxItem[];
  safety_flags: SafetyFlag[];
  status: string;
  pharmacist_notes?: string | null;
  override_notes?: string | null;
  verified_by?: string | null;
  dispensed_at?: string | null;
  min_confidence?: number;
  created_at: string;
}

export interface AuditEvent {
  id: number;
  agent_id: string;
  role: string;
  action: string;
  target_resource: string;
  status: string;
  reasoning: string;
  timestamp: string;
}

export interface EncounterView {
  encounter: { id: string; patient_id: string; doctor_id: string; token_id?: string | null; status: string; opened_at: string };
  patient: RegistryPatient;
  token: OpdToken | null;
  record_access: { active_consents: Consent[]; pending_request: AccessRequest | null };
  reports: ReportSummary[];
  prescriptions: Prescription[];
}

/* ── Fetch helpers ───────────────────────────────────────────────────────────── */
export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await authFetch(path, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body);
    throw new ApiError(res.status, detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const post = <T>(path: string, body?: unknown) =>
  api<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) });

/** Open a stored original report through the consent gate (token-authenticated blob). */
export async function openReportFile(reportId: string): Promise<void> {
  const res = await authFetch(`/api/reports/${reportId}/file`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(res.status, body.detail || 'Cannot open file');
  }
  const url = URL.createObjectURL(await res.blob());
  window.open(url, '_blank', 'noopener');
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

export function fmtTime(iso?: string | null): string {
  if (!iso) return '';
  const d = new Date(iso);
  return d.toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
}

export function rxLine(it: RxItem): string {
  const m = it.matched_medicine;
  const name = m ? `${m.brand_name} (${m.generic_name} ${m.strength})` : `${it.drug_name} ${it.strength || ''}`.trim();
  const freq = it.frequency_per_day ? `${it.frequency_per_day}× daily` : it.frequency || '';
  return `${name} · ${it.dose || ''} ${it.route || ''} · ${freq} · ${it.duration_days || '?'} days`.replace(/\s+/g, ' ');
}

export const AUDIT_LABEL: Record<string, string> = {
  RECORD_ACCESS: 'opened a report',
  RECORD_SEARCH: 'searched your reports',
  REPORT_UPLOADED: 'uploaded a report',
  CONSENT_GRANTED: 'was granted access',
  CONSENT_REVOKED: 'revoked access',
  CONSENT_REQUESTED: 'requested access',
  CONSENT_REQUEST_DENIED: 'request was denied',
  EMERGENCY_ACCESS_OPENED: 'used EMERGENCY access',
  EMERGENCY_ACCESS_REVIEWED: 'reviewed emergency access',
  FHIR_EXPORT: 'exported your record (FHIR)',
  OPD_TOKEN_ISSUED: 'issued an OPD token',
  ENCOUNTER_OPENED: 'started your consultation',
  SAFERX_PRESCRIPTION_EVALUATED: 'wrote a prescription (safety-checked)',
  SAFERX_PRESCRIPTION_REVIEWED: 'reviewed your prescription',
  SAFERX_PRESCRIPTION_AMENDED: 'corrected your prescription',
  PATIENT_CLINICAL_UPDATED: 'updated your clinical details',
};
