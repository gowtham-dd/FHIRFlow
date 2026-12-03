'use client';

import React, { useState } from 'react';
import { Bed, Bell, CalendarPlus, Check, ClipboardList, FileX2, Stethoscope, X } from 'lucide-react';
import {
  Claim, Doctor, DashboardStats, HospitalCapacity, OtBookingRequest,
  createAdminOperation, decideOtRequest,
} from '@/lib/api';
import { Badge, Button, Card, CardHeader, EmptyState, Field, Modal, PageHeader, Stat, StatusBadge, inputClass } from '../ui';

const DOCTOR_STATUS: Record<string, { label: string; tone: 'danger' | 'success' | 'info' | 'neutral' }> = {
  IN_SURGERY: { label: 'In surgery', tone: 'danger' },
  IN_OPERATION: { label: 'In surgery', tone: 'danger' },
  AVAILABLE: { label: 'Available', tone: 'success' },
  REGULAR_PATIENTS: { label: 'Seeing patients', tone: 'info' },
  ON_CALL: { label: 'On call', tone: 'info' },
  OFF_DUTY: { label: 'Off duty', tone: 'neutral' },
};

export default function AdminOverview({
  stats,
  capacity,
  otRequests,
  doctors,
  claims,
  onChanged,
}: {
  stats: DashboardStats | null;
  capacity: HospitalCapacity | null;
  otRequests: OtBookingRequest[];
  doctors: Doctor[];
  claims: Claim[];
  onChanged: () => void;
}) {
  const [decidingId, setDecidingId] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [form, setForm] = useState({
    patient_name: '',
    doctor_id: '',
    procedure_name: '',
    operating_theater: 'OT #1',
    scheduled_date: new Date().toISOString().split('T')[0],
    scheduled_time_slot: '10:30 AM',
  });

  const rejected = claims.filter((c) => (c.decision || c.status || '').toUpperCase() === 'REJECTED').slice(0, 5);
  const bedsPct = capacity ? Math.round((capacity.occupied_beds / Math.max(1, capacity.total_beds)) * 100) : 0;
  const otPct = capacity ? Math.round((capacity.in_use_ots / Math.max(1, capacity.total_ots)) * 100) : 0;

  const decide = async (id: string, decision: 'APPROVED' | 'REJECTED') => {
    setDecidingId(id);
    try {
      await decideOtRequest(id, decision);
      onChanged();
    } finally {
      setDecidingId(null);
    }
  };

  const submitOperation = async (e: React.FormEvent) => {
    e.preventDefault();
    const doc = doctors.find((d) => d.id === form.doctor_id) || doctors[0];
    if (!doc) return;
    setSubmitting(true);
    try {
      const when = new Date(form.scheduled_date).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
      await createAdminOperation({
        doctor_id: doc.id,
        doctor_name: doc.name,
        patient_name: form.patient_name,
        procedure_name: form.procedure_name,
        operating_theater: form.operating_theater,
        scheduled_time: `${when} at ${form.scheduled_time_slot}`,
      });
      setShowCreate(false);
      setForm((f) => ({ ...f, patient_name: '', procedure_name: '' }));
      onChanged();
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Today at a glance"
        subtitle="Capacity, approvals waiting on you, and who is available right now."
        actions={
          <Button icon={CalendarPlus} onClick={() => setShowCreate(true)}>
            Schedule operation
          </Button>
        }
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Beds available"
          icon={Bed}
          value={capacity ? capacity.available_beds : '—'}
          hint={capacity ? `${capacity.occupied_beds} of ${capacity.total_beds} occupied` : 'Loading…'}
          progress={bedsPct}
          tone={bedsPct > 85 ? 'warning' : 'brand'}
        />
        <Stat
          label="Operating theatres free"
          icon={Stethoscope}
          value={capacity ? capacity.available_ots : '—'}
          hint={capacity ? `${capacity.in_use_ots} in use · ${capacity.maintenance_ots} in maintenance` : 'Loading…'}
          progress={otPct}
        />
        <Stat
          label="Waiting for your approval"
          icon={Bell}
          value={otRequests.length}
          hint={otRequests.length ? 'OT booking requests from doctors' : 'Nothing pending'}
          tone={otRequests.length ? 'warning' : 'success'}
        />
        <Stat
          label="Claims processed"
          icon={ClipboardList}
          value={stats ? stats.total_claims : '—'}
          hint={stats ? `${stats.approved} approved · ${stats.rejected} rejected · ${stats.open_tickets} open tickets` : 'Loading…'}
          tone="ai"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        {/* Approvals */}
        <Card className="xl:col-span-3">
          <CardHeader
            icon={Bell}
            title="OT booking requests"
            subtitle="Approve to reserve the theatre and notify the doctor instantly."
            action={otRequests.length > 0 && <Badge tone="warning">{otRequests.length} pending</Badge>}
          />
          {otRequests.length === 0 ? (
            <EmptyState icon={Check} title="You're all caught up" hint="New requests from doctors will appear here." />
          ) : (
            <ul className="divide-y divide-zinc-100">
              {otRequests.map((r) => (
                <li key={r.id} className="flex flex-col gap-3 py-3.5 sm:flex-row sm:items-center">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-ink">{r.procedure_name}</span>
                      <StatusBadge status={r.urgency} />
                    </div>
                    <p className="mt-0.5 text-[13px] text-zinc-500">
                      {r.patient_name} · {r.doctor_name} · {r.ot_room} · {r.scheduled_time}
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <Button size="sm" variant="secondary" icon={X} disabled={decidingId === r.id} onClick={() => decide(r.id, 'REJECTED')}>
                      Decline
                    </Button>
                    <Button size="sm" icon={Check} loading={decidingId === r.id} onClick={() => decide(r.id, 'APPROVED')}>
                      Approve
                    </Button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>

        {/* Rejected claims */}
        <Card className="xl:col-span-2">
          <CardHeader icon={FileX2} title="Recently rejected claims" subtitle="Rejections trigger the voice agent to call the patient." />
          {rejected.length === 0 ? (
            <EmptyState title="No rejected claims" />
          ) : (
            <ul className="space-y-2">
              {rejected.map((c) => (
                <li key={c.id} className="rounded-xl border border-zinc-100 bg-zinc-50/60 px-3.5 py-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-medium text-ink">{c.patient_name || c.patient_id || 'Unknown patient'}</span>
                    <span className="font-mono text-xs text-zinc-400">{c.id}</span>
                  </div>
                  <p className="mt-0.5 line-clamp-2 text-[13px] text-zinc-500">{c.reasoning || c.description || c.procedure_code}</p>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      {/* Doctor roster */}
      <Card>
        <CardHeader icon={Stethoscope} title="Doctor roster" subtitle="Live availability and location." />
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {doctors.map((d) => {
            const st = DOCTOR_STATUS[d.status] || { label: d.status.replace(/_/g, ' ').toLowerCase(), tone: 'neutral' as const };
            return (
              <div key={d.id} className="rounded-xl border border-zinc-200 p-4">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-ink">{d.name}</div>
                    <div className="truncate text-[13px] text-zinc-500">{d.specialty}</div>
                  </div>
                  <Badge tone={st.tone} dot>
                    {st.label}
                  </Badge>
                </div>
                <div className="mt-3 text-[13px] text-zinc-500">
                  {d.current_location}
                  {d.shift_timing && <span className="text-zinc-400"> · {d.shift_timing}</span>}
                </div>
              </div>
            );
          })}
        </div>
      </Card>

      <Modal
        open={showCreate}
        onClose={() => setShowCreate(false)}
        title="Schedule an operation"
        subtitle="Reserves the theatre and notifies the assigned doctor."
        footer={
          <>
            <Button variant="secondary" onClick={() => setShowCreate(false)}>
              Cancel
            </Button>
            <Button form="create-op" type="submit" loading={submitting} icon={Check}>
              Schedule & notify
            </Button>
          </>
        }
      >
        <form id="create-op" onSubmit={submitOperation} className="space-y-4">
          <Field label="Patient name">
            <input required className={inputClass} value={form.patient_name} placeholder="e.g. Robert Johnson"
              onChange={(e) => setForm({ ...form, patient_name: e.target.value })} />
          </Field>
          <Field label="Procedure">
            <input required className={inputClass} value={form.procedure_name} placeholder="e.g. Coronary artery bypass graft"
              onChange={(e) => setForm({ ...form, procedure_name: e.target.value })} />
          </Field>
          <Field label="Surgeon">
            <select required className={inputClass} value={form.doctor_id} onChange={(e) => setForm({ ...form, doctor_id: e.target.value })}>
              <option value="" disabled>
                Choose a doctor
              </option>
              {doctors.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} — {d.specialty} ({(DOCTOR_STATUS[d.status]?.label || d.status).toLowerCase()})
                </option>
              ))}
            </select>
          </Field>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <Field label="Theatre">
              <select className={inputClass} value={form.operating_theater} onChange={(e) => setForm({ ...form, operating_theater: e.target.value })}>
                {['OT #1', 'OT #2', 'OT #3', 'OT #4', 'OT #5'].map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </Field>
            <Field label="Date">
              <input type="date" required className={inputClass} value={form.scheduled_date}
                onChange={(e) => setForm({ ...form, scheduled_date: e.target.value })} />
            </Field>
            <Field label="Time">
              <select className={inputClass} value={form.scheduled_time_slot} onChange={(e) => setForm({ ...form, scheduled_time_slot: e.target.value })}>
                {['08:00 AM', '09:30 AM', '10:30 AM', '11:30 AM', '01:30 PM', '03:00 PM', '04:30 PM'].map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </select>
            </Field>
          </div>
        </form>
      </Modal>
    </div>
  );
}
