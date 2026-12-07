'use client';

import React, { useState } from 'react';
import {
  AlertTriangle, Camera, CheckCircle2, ClipboardList, Eye, FileText, Lock, Pill, Plus, Siren, Stethoscope, Trash2, User, Users,
} from 'lucide-react';
import { usePolling } from '@/lib/usePolling';
import { Badge, Button, Card, CardHeader, EmptyState, StatusBadge, inputClass } from '@/components/ui';
import { EncounterView, OpdToken, Prescription, api, fmtTime, openReportFile, post, rxLine } from '@/lib/fhirflow';
import { authFetch } from '@/lib/auth';

interface DoctorQueue {
  queue_date: string;
  doctor: { doctor_id: string; doctor_name: string; department: string; delay_mins: number } | null;
  tokens: OpdToken[];
}

/** The doctor's OPD day: queue -> start consult -> one visit screen (patient, records, prescription). */
export default function DoctorConsultHub() {
  const [queue, setQueue] = useState<DoctorQueue | null>(null);
  const [encounterId, setEncounterId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [delay, setDelay] = useState('');

  const loadQueue = async () => {
    try {
      const q = await api<DoctorQueue>('/api/opd/doctor-queue');
      setQueue(q);
      const current = q.tokens.find((t) => t.status === 'IN_CONSULTATION');
      if (current?.encounter_id) setEncounterId((e) => e ?? current.encounter_id!);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  usePolling(loadQueue, 5000);

  const setStatus = async (t: OpdToken, status: string) => {
    setBusy(t.id);
    setError(null);
    try {
      const updated = await post<OpdToken>(`/api/opd/tokens/${t.id}/status`, { status });
      if (status === 'IN_CONSULTATION' && updated.encounter_id) setEncounterId(updated.encounter_id);
      if (status === 'COMPLETED' && t.encounter_id === encounterId) setEncounterId(null);
      await loadQueue();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const waiting = queue?.tokens.filter((t) => ['WAITING', 'CALLED', 'IN_CONSULTATION'].includes(t.status)) ?? [];
  const done = queue?.tokens.filter((t) => ['COMPLETED', 'NO_SHOW'].includes(t.status)) ?? [];

  return (
    <div className="grid gap-6 xl:grid-cols-[360px_1fr]">
      <div className="space-y-6">
        <Card>
          <CardHeader icon={Users} title="My OPD queue today"
            subtitle={queue?.doctor ? `${queue.doctor.department} · ${waiting.length} active · ${done.length} done` : 'Loading…'} />
          {error && <p className="mb-3 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}
          {waiting.length === 0 ? <EmptyState icon={CheckCircle2} title="Queue is clear" /> : (
            <ul className="space-y-2">
              {waiting.map((t) => (
                <li key={t.id} className={`rounded-xl border p-3 ${t.status === 'IN_CONSULTATION' ? 'border-brand-300 bg-brand-50' : 'border-zinc-200'}`}>
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-sm font-semibold text-ink">{t.token_number} · {t.patient_name}</div>
                      <div className="text-xs text-zinc-500">
                        {t.visit_type === 'BOOKED' ? `Booked ${t.scheduled_time ? new Date(t.scheduled_time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''}` : 'Walk-in'}
                        {t.status === 'WAITING' ? ` · ~${t.predicted_wait_mins} min` : ''}
                      </div>
                    </div>
                    <StatusBadge status={t.status} />
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {t.status === 'WAITING' && <Button size="sm" variant="secondary" loading={busy === t.id} onClick={() => setStatus(t, 'CALLED')}>Call</Button>}
                    {['WAITING', 'CALLED'].includes(t.status) && <Button size="sm" icon={Stethoscope} disabled={busy === t.id} onClick={() => setStatus(t, 'IN_CONSULTATION')}>Start consult</Button>}
                    {t.status === 'CALLED' && <Button size="sm" variant="ghost" disabled={busy === t.id} onClick={() => setStatus(t, 'NO_SHOW')}>No-show</Button>}
                    {t.status === 'IN_CONSULTATION' && (
                      <>
                        <Button size="sm" variant="secondary" onClick={() => setEncounterId(t.encounter_id || null)}>Open visit</Button>
                        <Button size="sm" variant="success" loading={busy === t.id} onClick={() => setStatus(t, 'COMPLETED')}>Complete</Button>
                      </>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card>
          <CardHeader icon={AlertTriangle} title="Running late?" subtitle="Front desk gets a proposal to move walk-ins to a free colleague" />
          <div className="flex gap-2">
            <input className={inputClass} type="number" min={0} max={480} placeholder="Minutes late" value={delay} onChange={(e) => setDelay(e.target.value)} />
            <Button disabled={delay === '' || !queue?.doctor} onClick={async () => {
              try {
                await post(`/api/opd/doctors/${queue!.doctor!.doctor_id}/delay`, { delay_mins: Number(delay) });
                setDelay('');
                await loadQueue();
              } catch (e) {
                setError((e as Error).message);
              }
            }}>Report</Button>
          </div>
          {queue?.doctor && queue.doctor.delay_mins > 0 && <p className="mt-2 text-xs text-amber-700">Current delay: {queue.doctor.delay_mins} min</p>}
        </Card>
      </div>
      {encounterId ? <VisitPanel encounterId={encounterId} /> : (
        <Card><EmptyState icon={Stethoscope} title="No visit open" hint="Start a consult from your queue to see the patient, their consented records and write a safety-checked prescription." /></Card>
      )}
    </div>
  );
}

interface DraftItem { drug_name: string; strength: string; dose: string; frequency_per_day: number; duration_days: number }
const EMPTY_ITEM: DraftItem = { drug_name: '', strength: '', dose: '1 tablet', frequency_per_day: 2, duration_days: 5 };

function VisitPanel({ encounterId }: { encounterId: string }) {
  const [v, setV] = useState<EncounterView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [items, setItems] = useState<DraftItem[]>([{ ...EMPTY_ITEM }]);
  const [weight, setWeight] = useState('');
  const [allergyText, setAllergyText] = useState('');
  const [brands, setBrands] = useState<string[]>([]);
  const [scanFile, setScanFile] = useState<File | null>(null);

  const load = async () => {
    try {
      setV(await api<EncounterView>(`/api/encounters/${encounterId}`));
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  usePolling(load, 5000, encounterId);
  usePolling(async () => {
    const r = await api<{ medicines: { brand_name: string }[] }>('/api/medicines/search?limit=300').catch(() => null);
    if (r) setBrands(Array.from(new Set(r.medicines.map((m) => m.brand_name))));
  }, 600000);

  const run = async (key: string, fn: () => Promise<unknown>) => {
    setBusy(key);
    setErr(null);
    try {
      await fn();
      await load();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  if (!v) return <Card><p className="text-sm text-zinc-500">{err || 'Loading visit…'}</p></Card>;
  const p = v.patient;
  const hasAccess = v.record_access.active_consents.length > 0;
  const needsWeight = p.weight_kg == null;

  return (
    <div className="space-y-6">
      {err && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">{err}</div>}
      <Card>
        <CardHeader icon={User} title={`${p.name} · ${p.age ?? '?'} y · ${p.gender || ''}`}
          subtitle={`Visit ${v.encounter.id}${v.token ? ` · token ${v.token.token_number}` : ''} · opened ${fmtTime(v.encounter.opened_at)}`} />
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl bg-zinc-50 p-3">
            <div className="text-xs text-zinc-500">Weight</div>
            {needsWeight ? (
              <div className="mt-1 flex gap-2">
                <input className={inputClass} type="number" placeholder="kg" value={weight} onChange={(e) => setWeight(e.target.value)} />
                <Button size="sm" disabled={!weight} onClick={() => run('w', () => api(`/api/registry/patients/${p.id}/clinical`, { method: 'PATCH', body: JSON.stringify({ weight_kg: Number(weight) }) }))}>Save</Button>
              </div>
            ) : <div className="text-lg font-semibold">{p.weight_kg} kg</div>}
          </div>
          <div className="rounded-xl bg-zinc-50 p-3">
            <div className="text-xs text-zinc-500">Allergies</div>
            {p.allergies_recorded ? (
              <div className="mt-1 flex flex-wrap gap-1">{p.allergies.length ? p.allergies.map((a) => <Badge key={a} tone="danger">{a}</Badge>) : <span className="text-sm text-zinc-500">No known allergies</span>}</div>
            ) : (
              <div className="mt-1 space-y-1">
                <Badge tone="warning">Not recorded — ask the patient</Badge>
                <div className="flex gap-2">
                  <input className={inputClass} placeholder="e.g. Penicillin, Sulfa or None" value={allergyText} onChange={(e) => setAllergyText(e.target.value)} />
                  <Button size="sm" disabled={!allergyText.trim()} onClick={() => run('al', () => api(`/api/registry/patients/${p.id}/clinical`, {
                    method: 'PATCH',
                    body: JSON.stringify({ allergies: allergyText.split(',').map((x) => x.trim()).filter(Boolean) }),
                  }))}>Save</Button>
                </div>
              </div>
            )}
          </div>
          <div className="rounded-xl bg-zinc-50 p-3">
            <div className="text-xs text-zinc-500">Current medicines</div>
            <div className="mt-1 flex flex-wrap gap-1">{p.current_meds.length ? p.current_meds.map((m) => <Badge key={m} tone="info">{m}</Badge>) : <span className="text-sm text-zinc-500">None recorded</span>}</div>
          </div>
        </div>
      </Card>

      <Card>
        <CardHeader icon={Lock} title="Patient records" subtitle={hasAccess ? `Access until ${fmtTime(v.record_access.active_consents[0].expires_at)}` : 'Patient consent needed to open reports'}
          action={!hasAccess && !v.record_access.pending_request ? (
            <div className="flex gap-2">
              <Button size="sm" loading={busy === 'req'} onClick={() => run('req', () => post('/api/consent-requests', { patient_id: p.id, purpose: 'OPD consultation', encounter_id: v.encounter.id, duration_hours: 24 }))}>Request access</Button>
              <Button size="sm" variant="danger" icon={Siren} onClick={() => {
                const reason = window.prompt('Emergency access (1 hour, audited, patient is notified). Clinical reason:');
                if (reason) run('em', () => post('/api/consents/emergency', { patient_id: p.id, reason }));
              }}>Emergency</Button>
            </div>
          ) : undefined} />
        {v.record_access.pending_request && !hasAccess && (
          <p className="mb-3 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800">Waiting for {p.first_name} to approve on their phone…</p>
        )}
        {v.reports.length === 0 ? <EmptyState icon={FileText} title={hasAccess ? 'No reports shared' : 'No reports visible yet'} /> : (
          <ul className="divide-y divide-zinc-100">
            {v.reports.map((r) => (
              <li key={r.id} className="flex items-start justify-between gap-3 py-3">
                <div>
                  <div className="text-sm font-medium text-ink">{r.title} <span className="text-xs text-zinc-400">{r.report_type} · {fmtTime(r.created_at)}</span></div>
                  <p className="text-sm text-zinc-600">{r.ai_summary}</p>
                </div>
                {r.has_file && <Button size="sm" variant="secondary" icon={Eye} onClick={() => openReportFile(r.id).catch((e) => setErr(e.message))}>Original</Button>}
              </li>
            ))}
          </ul>
        )}
      </Card>

      <Card>
        <CardHeader icon={Pill} title="Prescription" subtitle="Checked against this patient's allergies, medicines, age and weight before it reaches the pharmacist" />
        <datalist id="kb-brands">{brands.map((b) => <option key={b} value={b} />)}</datalist>
        <div className="space-y-2">
          {items.map((it, i) => (
            <div key={i} className="grid grid-cols-12 gap-2">
              <input className={`${inputClass} col-span-3`} list="kb-brands" placeholder="Medicine (brand or generic)" value={it.drug_name}
                onChange={(e) => setItems((s) => s.map((x, j) => (j === i ? { ...x, drug_name: e.target.value } : x)))} />
              <input className={`${inputClass} col-span-2`} placeholder="650 mg" value={it.strength}
                onChange={(e) => setItems((s) => s.map((x, j) => (j === i ? { ...x, strength: e.target.value } : x)))} />
              <input className={`${inputClass} col-span-2`} placeholder="1 tablet" value={it.dose}
                onChange={(e) => setItems((s) => s.map((x, j) => (j === i ? { ...x, dose: e.target.value } : x)))} />
              <select className={`${inputClass} col-span-2`} value={it.frequency_per_day} aria-label="Times per day"
                onChange={(e) => setItems((s) => s.map((x, j) => (j === i ? { ...x, frequency_per_day: Number(e.target.value) } : x)))}>
                {[1, 2, 3, 4].map((n) => <option key={n} value={n}>{n}× / day</option>)}
              </select>
              <input className={`${inputClass} col-span-2`} type="number" min={1} value={it.duration_days} aria-label="Days" title="Days"
                onChange={(e) => setItems((s) => s.map((x, j) => (j === i ? { ...x, duration_days: Number(e.target.value) } : x)))} />
              <button className="col-span-1 text-zinc-400 hover:text-rose-600" aria-label="Remove" onClick={() => setItems((s) => s.filter((_, j) => j !== i))}><Trash2 className="mx-auto h-4 w-4" /></button>
            </div>
          ))}
        </div>
        <div className="mt-3 flex gap-2">
          <Button size="sm" variant="ghost" icon={Plus} onClick={() => setItems((s) => [...s, { ...EMPTY_ITEM }])}>Add medicine</Button>
          <Button size="sm" icon={ClipboardList} loading={busy === 'rx'} disabled={!items.some((x) => x.drug_name.trim())}
            onClick={() => run('rx', async () => {
              await post('/api/prescriptions/digitize', {
                patient_id: p.id, encounter_id: v.encounter.id,
                items: items.filter((x) => x.drug_name.trim()).map((x) => ({ ...x, frequency: `${x.frequency_per_day}x daily` })),
              });
              setItems([{ ...EMPTY_ITEM }]);
            })}>Check & send to pharmacy</Button>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-2 rounded-xl border border-dashed border-zinc-300 p-3">
          <Camera className="h-4 w-4 text-zinc-500" />
          <span className="text-sm text-zinc-600">Paper prescription from another doctor?</span>
          <input type="file" accept="image/*" capture="environment" className="text-xs" aria-label="Prescription photo"
            onChange={(e) => setScanFile(e.target.files?.[0] || null)} />
          <Button size="sm" variant="secondary" disabled={!scanFile} loading={busy === 'scan'} onClick={() => run('scan', async () => {
            const fd = new FormData();
            fd.append('patient_id', p.id);
            fd.append('encounter_id', v.encounter.id);
            fd.append('file', scanFile!);
            const res = await authFetch('/api/prescriptions/upload', { method: 'POST', body: fd });
            if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Scan failed');
            setScanFile(null);
          })}>Scan &amp; check</Button>
          <span className="w-full text-xs text-zinc-500">Gemini reads it; any field below 90% confidence or any unrecognised drug name comes back to you to confirm.</span>
        </div>
        <div className="mt-5 space-y-3">
          {v.prescriptions.map((rx) => <RxCard key={rx.id} rx={rx} busy={busy} run={run} />)}
        </div>
      </Card>
    </div>
  );
}

function RxCard({ rx, busy, run }: { rx: Prescription; busy: string | null; run: (k: string, fn: () => Promise<unknown>) => void }) {
  return (
    <div className="rounded-xl border border-zinc-200 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-mono text-xs text-zinc-500">{rx.id}</span>
        <StatusBadge status={rx.status} />
      </div>
      {rx.items.map((it, i) => <div key={i} className="text-sm text-ink">{rxLine(it)}</div>)}
      {rx.safety_flags.length > 0 && (
        <ul className="mt-2 space-y-1">
          {rx.safety_flags.map((f, i) => (
            <li key={i} className={`rounded-lg px-2 py-1 text-xs ${['HIGH', 'CRITICAL'].includes(f.severity) ? 'bg-rose-50 text-rose-700' : 'bg-amber-50 text-amber-800'}`}>
              <b>[{f.severity}] {f.type.replace(/_/g, ' ')}</b> {f.drug}: {f.detail}
            </li>
          ))}
        </ul>
      )}
      {rx.status === 'PRESCRIBER_CONFIRMATION_REQUIRED' && (
        <div className="mt-2 flex gap-2">
          <Button size="sm" loading={busy === rx.id} onClick={() => run(rx.id, () => post(`/api/prescriptions/${rx.id}/review`, { decision: 'CONFIRMED' }))}>Confirm as written</Button>
          <Button size="sm" variant="danger" onClick={() => {
            const notes = window.prompt('Reason for rejecting?');
            if (notes) run(rx.id, () => post(`/api/prescriptions/${rx.id}/review`, { decision: 'REJECTED', notes }));
          }}>Reject</Button>
        </div>
      )}
    </div>
  );
}
