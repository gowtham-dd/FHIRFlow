'use client';

import React, { useState } from 'react';
import {
  AlertTriangle, CheckCircle2, Clock, Eye, FileText, Lock, Pill, ShieldAlert, ShieldCheck, Ticket, XCircle,
} from 'lucide-react';
import { usePolling } from '@/lib/usePolling';
import { Badge, Button, Card, CardHeader, EmptyState, StatusBadge, inputClass } from '@/components/ui';
import {
  AUDIT_LABEL, AccessRequest, AuditEvent, Consent, MyToken, OpdDoctor, Prescription, RegistryPatient, ReportSummary,
  api, fmtTime, openReportFile, post, rxLine,
} from '@/lib/fhirflow';

interface Overview {
  patient: RegistryPatient;
  tokens: MyToken[];
  pending_requests: AccessRequest[];
  consents: Consent[];
  prescriptions: Prescription[];
  reports: ReportSummary[];
}

const RX_PATIENT_TEXT: Record<string, string> = {
  PRESCRIBER_CONFIRMATION_REQUIRED: 'Your doctor is confirming a detail',
  NEEDS_PHARMACIST_REVIEW: 'Pharmacist is checking it',
  REVIEW_READY: 'Pharmacist is checking it',
  PHARMACIST_VERIFIED: 'Checked — ready to collect',
  DISPENSED: 'Dispensed',
  REJECTED: 'Needs changes — hospital will contact you',
};

/** Everything a patient needs for today's visit: live token, access requests, who can see records, Rx. */
export default function PatientVisitHub() {
  const [ov, setOv] = useState<Overview | null>(null);
  const [audit, setAudit] = useState<AuditEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const load = async () => {
    try {
      setOv(await api<Overview>('/api/me/overview'));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  usePolling(load, 5000);
  usePolling(async () => {
    const r = await api<{ audit_events: AuditEvent[] }>('/api/records/audit?limit=40').catch(() => null);
    if (r) setAudit(r.audit_events);
  }, 10000);

  const act = async (key: string, fn: () => Promise<unknown>) => {
    setBusy(key);
    try {
      await fn();
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  if (!ov) {
    return <Card>{error ? <p className="text-sm text-rose-600">{error}</p> : <p className="text-sm text-zinc-500">Loading your visit…</p>}</Card>;
  }

  const active = ov.consents.filter((c) => c.status === 'ACTIVE');
  return (
    <div className="space-y-6">
      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">{error}</div>}

      <div className="grid gap-6 lg:grid-cols-2">
        <TokenCard tokens={ov.tokens} onBooked={load} />
        <Card>
          <CardHeader icon={ShieldAlert} title="Requests to see your records"
            subtitle="Nobody can open your reports unless you say yes" />
          {ov.pending_requests.length === 0 ? (
            <EmptyState icon={CheckCircle2} title="No pending requests" />
          ) : (
            <div className="space-y-3">
              {ov.pending_requests.map((r) => (
                <RequestCard key={r.id} req={r} reports={ov.reports} busy={busy}
                  onDecide={(decision, ids, hours) => act(r.id, () => post(`/api/consent-requests/${r.id}/decide`,
                    { decision, report_ids: ids, duration_hours: hours }))} />
              ))}
            </div>
          )}
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader icon={Lock} title="Who can see my records now" subtitle="Access ends automatically; revoke any time" />
          {active.length === 0 ? (
            <EmptyState icon={Lock} title="Only you can see your records" />
          ) : (
            <ul className="divide-y divide-zinc-100">
              {active.map((c) => (
                <li key={c.id} className="flex items-center justify-between gap-3 py-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-sm font-medium text-ink">
                      {c.grantee_name}
                      {c.consent_type === 'EMERGENCY' && <Badge tone="danger">Emergency</Badge>}
                    </div>
                    <div className="text-xs text-zinc-500">
                      {c.report_ids.includes('*') ? 'All reports' : `${c.report_ids.length} report(s)`} · until {fmtTime(c.expires_at)}
                      {c.reason ? ` · ${c.reason}` : ''}
                    </div>
                  </div>
                  <Button size="sm" variant="danger" icon={XCircle} loading={busy === c.id}
                    onClick={() => act(c.id, () => post(`/api/consents/${c.id}/revoke`))}>Revoke</Button>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card>
          <CardHeader icon={Pill} title="My prescriptions" subtitle="Safety-checked by the pharmacist before you collect" />
          {ov.prescriptions.length === 0 ? (
            <EmptyState icon={Pill} title="No prescriptions yet" />
          ) : (
            <ul className="space-y-3">
              {ov.prescriptions.slice(0, 5).map((rx) => (
                <li key={rx.id} className="rounded-xl border border-zinc-200 p-3">
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="text-xs font-mono text-zinc-500">{rx.id} · {fmtTime(rx.created_at)}</span>
                    <Badge tone={rx.status === 'REJECTED' ? 'danger' : ['PHARMACIST_VERIFIED', 'DISPENSED'].includes(rx.status) ? 'success' : 'warning'}>
                      {RX_PATIENT_TEXT[rx.status] || rx.status}
                    </Badge>
                  </div>
                  {rx.items.map((it, i) => <div key={i} className="text-sm text-ink">{rxLine(it)}</div>)}
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader icon={FileText} title="My reports" subtitle="AI summaries; open the original document" />
          {ov.reports.length === 0 ? <EmptyState icon={FileText} title="No reports yet" /> : (
            <ul className="divide-y divide-zinc-100">
              {ov.reports.map((r) => (
                <li key={r.id} className="py-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-sm font-medium text-ink">{r.title} <span className="text-xs text-zinc-400">{r.report_type}</span></div>
                    {r.has_file && (
                      <Button size="sm" variant="secondary" icon={Eye} onClick={() => openReportFile(r.id).catch((e) => setError(e.message))}>Open</Button>
                    )}
                  </div>
                  <p className="text-xs text-zinc-500">{r.ai_summary}</p>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card>
          <CardHeader icon={Eye} title="Access log" subtitle="Every view, search, grant and denial on your record" />
          {audit.length === 0 ? <EmptyState icon={Eye} title="No activity yet" /> : (
            <ul className="max-h-80 space-y-2 overflow-auto pr-1">
              {audit.map((e) => (
                <li key={e.id} className="flex items-start gap-2 text-sm">
                  <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${e.status === 'DENIED' || e.status === 'NO_ACCESS' ? 'bg-rose-500' : e.status === 'BREAK_GLASS' ? 'bg-amber-500' : 'bg-emerald-500'}`} />
                  <span className="text-ink">
                    <b>{e.agent_id === ov.patient.id ? 'You' : e.agent_id}</b> {AUDIT_LABEL[e.action] || e.action.toLowerCase().replace(/_/g, ' ')}
                    {e.status === 'DENIED' && <b className="text-rose-600"> — blocked</b>}
                    <span className="block text-xs text-zinc-400">{fmtTime(e.timestamp)} · {e.target_resource}</span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}

function TokenCard({ tokens, onBooked }: { tokens: MyToken[]; onBooked: () => void }) {
  const [doctors, setDoctors] = useState<OpdDoctor[]>([]);
  const [doctorId, setDoctorId] = useState('');
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  usePolling(async () => {
    if (tokens.some((t) => ['WAITING', 'CALLED', 'IN_CONSULTATION'].includes(t.status))) return;
    const r = await api<{ doctors: OpdDoctor[] }>('/api/opd/doctors').catch(() => null);
    if (r) setDoctors(r.doctors.filter((d) => d.available));
  }, 30000, tokens.length);

  const live = tokens.filter((t) => ['WAITING', 'CALLED', 'IN_CONSULTATION'].includes(t.status));
  return (
    <Card>
      <CardHeader icon={Ticket} title="My OPD token today" subtitle="Live position — updates every few seconds" />
      {live.length === 0 ? (
        <div className="space-y-3">
          <p className="text-sm text-zinc-500">You don&apos;t have a token today. At the hospital? Join the queue:</p>
          <div className="flex gap-2">
            <select className={inputClass} value={doctorId} onChange={(e) => setDoctorId(e.target.value)} aria-label="Doctor">
              <option value="">Choose doctor…</option>
              {doctors.map((d) => <option key={d.doctor_id} value={d.doctor_id}>{d.doctor_name} · {d.department}</option>)}
            </select>
            <Button disabled={!doctorId} loading={loading} onClick={async () => {
              setLoading(true);
              setErr(null);
              try {
                await post('/api/opd/tokens', { doctor_id: doctorId, visit_type: 'WALK_IN' });
                onBooked();
              } catch (e) {
                setErr((e as Error).message);
              } finally {
                setLoading(false);
              }
            }}>I&apos;m here</Button>
          </div>
          {err && <p className="text-sm text-rose-600">{err}</p>}
        </div>
      ) : live.map((t) => (
        <div key={t.id} className="rounded-2xl bg-brand-50 p-5">
          <div className="flex items-start justify-between">
            <div>
              <div className="text-xs uppercase tracking-wide text-brand-700">{t.department} · {t.doctor_name}</div>
              <div className="mt-1 text-4xl font-semibold text-ink">{t.token_number}</div>
            </div>
            <StatusBadge status={t.status} />
          </div>
          {t.status === 'WAITING' && (
            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded-xl bg-white p-3"><div className="text-xs text-zinc-500">People ahead</div><div className="text-2xl font-semibold">{t.people_ahead ?? '–'}</div></div>
              <div className="rounded-xl bg-white p-3"><div className="text-xs text-zinc-500">Estimated wait</div><div className="text-2xl font-semibold">~{t.predicted_wait_mins} min</div></div>
            </div>
          )}
          {t.status === 'CALLED' && <p className="mt-3 flex items-center gap-2 text-sm font-medium text-emerald-700"><Clock className="h-4 w-4" />Please go to the consultation room now.</p>}
          {t.status === 'IN_CONSULTATION' && <p className="mt-3 text-sm text-brand-700">You are with the doctor.</p>}
          {t.doctor_delay_mins > 0 && t.status === 'WAITING' && (
            <p className="mt-3 flex items-center gap-2 text-sm text-amber-700"><AlertTriangle className="h-4 w-4" />Doctor is running {t.doctor_delay_mins} min late (included above).</p>
          )}
          {t.reassigned_from_doctor_id && <p className="mt-2 text-xs text-zinc-600">Moved from {t.reassigned_from_doctor_id} to a free doctor to cut your wait.</p>}
        </div>
      ))}
    </Card>
  );
}

function RequestCard({ req, reports, busy, onDecide }: {
  req: AccessRequest;
  reports: ReportSummary[];
  busy: string | null;
  onDecide: (decision: 'APPROVE' | 'DENY', reportIds: string[], hours: number) => void;
}) {
  const [selected, setSelected] = useState<string[]>(reports.map((r) => r.id));
  const [hours, setHours] = useState(req.duration_hours || 24);
  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  return (
    <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
      <div className="text-sm font-semibold text-ink">{req.requester_name || req.requester_id} <span className="font-normal text-zinc-500">({req.requester_role.toLowerCase()})</span></div>
      <div className="text-sm text-zinc-700">Purpose: {req.purpose}</div>
      <div className="mt-3 space-y-1">
        <div className="text-xs font-medium text-zinc-500">Share these reports</div>
        {reports.length === 0 && <div className="text-xs text-zinc-500">You have no reports yet; approving shares future reports in this period.</div>}
        {reports.map((r) => (
          <label key={r.id} className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={selected.includes(r.id)} onChange={() => toggle(r.id)} /> {r.title}
          </label>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <select className={`${inputClass} w-auto`} value={hours} onChange={(e) => setHours(Number(e.target.value))} aria-label="Duration">
          {[1, 6, 24, 72, 168].map((h) => <option key={h} value={h}>{h < 24 ? `${h} hour${h > 1 ? 's' : ''}` : `${h / 24} day${h > 24 ? 's' : ''}`}</option>)}
        </select>
        <Button size="sm" variant="success" icon={ShieldCheck} loading={busy === req.id}
          disabled={reports.length > 0 && selected.length === 0}
          onClick={() => onDecide('APPROVE', reports.length && selected.length < reports.length ? selected : ['*'], hours)}>
          Approve
        </Button>
        <Button size="sm" variant="danger" icon={XCircle} disabled={busy === req.id} onClick={() => onDecide('DENY', [], hours)}>Deny</Button>
      </div>
    </div>
  );
}
