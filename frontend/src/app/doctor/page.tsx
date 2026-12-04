'use client';

import React, { useCallback, useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import {
  Activity, Bell, CalendarDays, CalendarPlus, CheckCircle2, CircleAlert, ClipboardCheck, FlaskConical,
  HeartPulse, ScanLine, ShieldCheck, Sparkles, Stethoscope, Bot,
} from 'lucide-react';
import AppShell, { NavItem } from '@/components/AppShell';
import AgenticStudio from '@/components/AgenticStudio';
import AgentRunner from '@/components/AgentRunner';
import DoctorConsultHub from '@/components/fhirflow/DoctorConsultHub';
import DoctorCalendarWidget from '@/components/DoctorCalendarWidget';
import DoctorAnalyticsGraphs from '@/components/DoctorAnalyticsGraphs';
import EhrVitalsWidget from '@/components/EhrVitalsWidget';
import AnesthesiaRiskModal from '@/components/AnesthesiaRiskModal';
import {
  Badge, Button, Card, CardHeader, EmptyState, Field, Modal, PageHeader, StatusBadge, cx, inputClass,
} from '@/components/ui';
import {
  DoctorNotification, PatientRecord, Surgery,
  bookSurgeryApi, fetchDoctorNotifications, fetchPatients, fetchSurgeries, fetchSurgeryReadiness, orderScanApi,
  runDoctorClearanceAgent, runDoctorDispatchScanAgent, runDoctorReadinessAgent,
} from '@/lib/api';

type Section = 'opd' | 'studio' | 'today' | 'schedule' | 'patient' | 'agents';

const DOCTOR = { id: 'DOC001', name: 'Dr. Sarah Jenkins' };

interface Readiness {
  claim_id: string;
  readiness_score: number;
  status_label: string;
  checkpoints: Array<{ name: string; status: string; ready: boolean }>;
}

export default function DoctorPage() {
  const [section, setSection] = useState<Section>('opd');
  const [claimId, setClaimId] = useState('CLM001');
  const [readiness, setReadiness] = useState<Readiness | null>(null);
  const [surgeries, setSurgeries] = useState<Surgery[]>([]);
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [notifications, setNotifications] = useState<DoctorNotification[]>([]);
  const [showBook, setShowBook] = useState(false);
  const [showScan, setShowScan] = useState(false);
  const [showAsa, setShowAsa] = useState(false);
  const [asaDone, setAsaDone] = useState(false);
  const [cleared, setCleared] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [book, setBook] = useState({ patient_id: 'pat001', procedure_name: '', scheduled_time: '', operating_theater: 'OT #1' });
  const [scan, setScan] = useState({ patient_id: 'pat001', scan_name: '', priority: 'URGENT' });

  const load = useCallback(async () => {
    const [r, s, p, n] = await Promise.all([
      fetchSurgeryReadiness(claimId).catch(() => null),
      fetchSurgeries().catch(() => []),
      fetchPatients().catch(() => []),
      fetchDoctorNotifications(DOCTOR.id).catch(() => []),
    ]);
    if (r) setReadiness(r);
    setSurgeries(s);
    setPatients(p);
    setNotifications(n);
  }, [claimId]);

  usePolling(load, 6000, claimId);

  const flash = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 3500);
  };

  const patientName = (id: string) => {
    const p = patients.find((x) => x.id === id);
    return p ? `${p.first_name} ${p.last_name}` : id;
  };

  const submitBooking = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await bookSurgeryApi({
        doctor_id: DOCTOR.id,
        doctor_name: DOCTOR.name,
        patient_id: book.patient_id,
        patient_name: patientName(book.patient_id),
        procedure_name: book.procedure_name,
        operating_theater: book.operating_theater,
        scheduled_time: book.scheduled_time,
        readiness_score: readiness?.readiness_score ?? 80,
      });
      setShowBook(false);
      flash('Surgery booked — the patient has been notified.');
      load();
    } finally {
      setSaving(false);
    }
  };

  const submitScan = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await orderScanApi({
        doctor_id: DOCTOR.id,
        doctor_name: DOCTOR.name,
        patient_id: scan.patient_id,
        patient_name: patientName(scan.patient_id),
        scan_name: scan.scan_name,
        priority: scan.priority,
        uploaded_by: DOCTOR.name,
      });
      setShowScan(false);
      flash('Scan ordered — the lab and patient have been notified.');
    } finally {
      setSaving(false);
    }
  };

  const nav: NavItem<Section>[] = [
    { id: 'opd', label: 'OPD consults', icon: Stethoscope, hint: 'Queue, consented records and safety-checked prescriptions' },
    { id: 'studio', label: 'Agentic Studio', icon: Sparkles, hint: 'Ask, book, order and run your clinical agents in one place' },
    { id: 'today', label: 'Today', icon: ClipboardCheck, badge: notifications.length, hint: 'Readiness, upcoming surgeries and notifications' },
    { id: 'schedule', label: 'Schedule', icon: CalendarDays, hint: 'Your week' },
    { id: 'patient', label: 'Patient chart', icon: HeartPulse, hint: 'Vitals and performance' },
    { id: 'agents', label: 'Clinical agents', icon: Bot, hint: 'Readiness, clearance and scan dispatch' },
  ];

  const quickActions = (
    <>
      <Button variant="secondary" icon={ShieldCheck} onClick={() => setShowAsa(true)}>
        {asaDone ? 'ASA assessed' : 'Anesthesia risk'}
      </Button>
      <Button variant="secondary" icon={ScanLine} onClick={() => setShowScan(true)}>
        Order scan
      </Button>
      <Button icon={CalendarPlus} onClick={() => setShowBook(true)}>
        Book surgery
      </Button>
    </>
  );

  const upcoming = surgeries.filter((s) => s.doctor_id === DOCTOR.id || !s.doctor_id).slice(0, 6);

  return (
    <AppShell role="DOCTOR" nav={nav} active={section} onNavigate={setSection}>
      {section === 'opd' && <DoctorConsultHub />}

      {section === 'studio' && (
        <AgenticStudio
          role="DOCTOR"
          context={{ doctor_id: DOCTOR.id, doctor_name: DOCTOR.name }}
          onDataChanged={load}
          suggestions={[
            { label: 'Is my next surgery ready?', icon: ClipboardCheck, prompt: 'Is Robert Johnson ready for his CABG (claim CLM001)? Tell me what is still blocking it.' },
            { label: 'Order a pre-op scan', icon: ScanLine, prompt: 'Order an urgent pre-op cardiac CT scan for Robert Johnson (pat001).' },
            { label: 'My schedule', icon: CalendarDays, prompt: 'What surgeries do I have coming up, and do I have any new notifications?' },
            { label: 'Pre-op clearance', icon: ShieldCheck, prompt: 'Run the pre-op clearance agent for pat001 at ASA II and summarise the recommendation.' },
            { label: 'Request a theatre', icon: CalendarPlus, prompt: 'Request OT #2 tomorrow at 2 PM for a laparoscopic cholecystectomy for David Miller, routine urgency.' },
            { label: 'Free up time', icon: Activity, prompt: 'Free up my Friday morning for OPD.' },
          ]}
        />
      )}

      {section === 'today' && (
        <div className="space-y-6">
          <PageHeader title={`Good day, ${DOCTOR.name.split(' ').slice(0, 2).join(' ')}`} subtitle="Cardiothoracic Surgery" actions={quickActions} />

          {toast && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800 animate-fade-in">
              <CheckCircle2 className="h-4 w-4" /> {toast}
            </div>
          )}

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
            {/* Readiness */}
            <Card className="xl:col-span-3">
              <CardHeader
                icon={Stethoscope}
                title="Surgery readiness"
                subtitle="Five pre-op checks, updated live from lab, admin and insurance."
                action={
                  <select className="rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-sm focus:border-brand-400 focus:outline-none" value={claimId} onChange={(e) => setClaimId(e.target.value)}>
                    <option value="CLM001">CLM001 · CABG</option>
                    <option value="CLM002">CLM002 · Knee replacement</option>
                  </select>
                }
              />
              {readiness ? (
                <>
                  <div className="flex items-center gap-5 rounded-xl bg-zinc-50 p-4">
                    <div
                      className="relative flex h-20 w-20 shrink-0 items-center justify-center rounded-full"
                      style={{
                        background: `conic-gradient(var(--color-${readiness.readiness_score === 100 ? 'brand-500' : 'ai-500'}) ${readiness.readiness_score * 3.6}deg, var(--color-zinc-200) 0deg)`,
                      }}
                    >
                      <span className="flex h-16 w-16 items-center justify-center rounded-full bg-white text-lg font-semibold text-ink">{readiness.readiness_score}%</span>
                    </div>
                    <div>
                      <StatusBadge status={readiness.readiness_score === 100 ? 'READY' : 'BLOCKED'} />
                      <p className="mt-1.5 text-sm text-zinc-600">{readiness.status_label}</p>
                    </div>
                  </div>
                  <ul className="mt-4 divide-y divide-zinc-100">
                    {readiness.checkpoints.map((c) => (
                      <li key={c.name} className="flex items-center gap-3 py-2.5">
                        {c.ready ? <CheckCircle2 className="h-5 w-5 text-emerald-500" /> : <CircleAlert className="h-5 w-5 text-amber-500" />}
                        <span className="flex-1 text-sm text-ink">{c.name}</span>
                        <StatusBadge status={c.status} />
                      </li>
                    ))}
                  </ul>
                  <div className="mt-4 flex items-center justify-between gap-3 border-t border-zinc-100 pt-4">
                    <p className="text-[13px] text-zinc-500">Your sign-off is recorded in the audit trail.</p>
                    <Button
                      variant={cleared ? 'success' : 'primary'}
                      icon={cleared ? CheckCircle2 : ShieldCheck}
                      disabled={cleared || readiness.readiness_score < 100}
                      onClick={() => setCleared(true)}
                      title={readiness.readiness_score < 100 ? 'All five checks must pass first' : undefined}
                    >
                      {cleared ? 'Cleared for surgery' : 'Clear for surgery'}
                    </Button>
                  </div>
                </>
              ) : (
                <EmptyState icon={Stethoscope} title="Loading readiness…" />
              )}
            </Card>

            {/* Notifications */}
            <Card className="xl:col-span-2">
              <CardHeader icon={Bell} title="Notifications" action={notifications.length > 0 && <Badge tone="warning">{notifications.length}</Badge>} />
              {notifications.length === 0 ? (
                <EmptyState title="No new notifications" />
              ) : (
                <ul className="max-h-[420px] space-y-2 overflow-y-auto">
                  {notifications.map((n) => (
                    <li key={n.id} className="rounded-xl border border-zinc-100 bg-zinc-50/60 px-3.5 py-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-medium text-ink">{n.title}</span>
                        <StatusBadge status={n.type} />
                      </div>
                      <p className="mt-0.5 text-[13px] text-zinc-500">{n.message}</p>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          <Card>
            <CardHeader icon={CalendarDays} title="Upcoming surgeries" action={<Button size="sm" variant="ghost" onClick={() => setSection('schedule')}>Open schedule</Button>} />
            {upcoming.length === 0 ? (
              <EmptyState title="Nothing scheduled" />
            ) : (
              <ul className="divide-y divide-zinc-100">
                {upcoming.map((s) => (
                  <li key={s.id} className="flex flex-col gap-1 py-3 sm:flex-row sm:items-center sm:gap-4">
                    <span className="w-44 shrink-0 text-[13px] font-medium text-zinc-600">{s.scheduled_time}</span>
                    <span className="flex-1">
                      <span className="block text-sm text-ink">{s.procedure_name}</span>
                      <span className="block text-[13px] text-zinc-500">{s.patient_name} · {s.operating_theater}</span>
                    </span>
                    <span className="flex items-center gap-2">
                      <span className={cx('text-[13px] font-medium', s.readiness_score >= 100 ? 'text-emerald-600' : 'text-amber-600')}>{s.readiness_score}% ready</span>
                      <StatusBadge status={s.status} />
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      )}

      {section === 'schedule' && (
        <div>
          <PageHeader title="Schedule" subtitle="Click any booking for details, or add a block." actions={<Button icon={CalendarPlus} onClick={() => setShowBook(true)}>Book surgery</Button>} />
          <DoctorCalendarWidget surgeries={surgeries} onRefreshSchedule={load} />
        </div>
      )}

      {section === 'patient' && (
        <div className="space-y-6">
          <PageHeader title="Patient chart" subtitle="Live vitals for your next surgical patient and your recent performance." actions={quickActions} />
          <EhrVitalsWidget />
          <DoctorAnalyticsGraphs />
        </div>
      )}

      {section === 'agents' && (
        <div>
          <PageHeader title="Clinical agents" subtitle="Each agent reads the chart, reasons with Gemini and records an audit entry." />
          <AgentRunner
            agents={[
              {
                id: 'readiness',
                name: 'Surgery readiness coordinator',
                description: 'Checks labs, imaging, blood bank, insurance and theatre allocation for a surgical claim.',
                icon: ClipboardCheck,
                inputs: [{ key: 'claim', label: 'Claim', options: [{ value: 'CLM001', label: 'CLM001 · CABG' }, { value: 'CLM002', label: 'CLM002 · Knee' }] }],
                defaults: { claim: 'CLM001' },
                run: (v) => runDoctorReadinessAgent(v.claim || 'CLM001'),
              },
              {
                id: 'clearance',
                name: 'Pre-op clinical clearance',
                description: 'Reviews EHR vitals and the ASA physical-status class to recommend clearance.',
                icon: ShieldCheck,
                inputs: [
                  { key: 'patient', label: 'Patient', options: (patients.length ? patients : [{ id: 'pat001', first_name: 'Robert', last_name: 'Johnson' } as PatientRecord]).map((p) => ({ value: p.id, label: `${p.first_name} ${p.last_name}` })) },
                  { key: 'asa', label: 'ASA class', options: ['ASA_I', 'ASA_II', 'ASA_III', 'ASA_IV'].map((a) => ({ value: a, label: a.replace('_', ' ') })) },
                ],
                defaults: { patient: 'pat001', asa: 'ASA_II' },
                run: (v) => runDoctorClearanceAgent(v.patient || 'pat001', v.asa || 'ASA_II'),
              },
              {
                id: 'dispatch',
                name: 'Diagnostic scan dispatcher',
                description: 'Turns your order into a FHIR ServiceRequest and sends it to the lab queue.',
                icon: FlaskConical,
                inputs: [
                  { key: 'scan', label: 'Scan', placeholder: 'e.g. Pre-op cardiac MRI' },
                  { key: 'priority', label: 'Priority', options: ['ROUTINE', 'URGENT', 'EMERGENCY'].map((p) => ({ value: p, label: p.toLowerCase() })) },
                ],
                defaults: { scan: 'Pre-op cardiac MRI', priority: 'URGENT' },
                run: (v) =>
                  runDoctorDispatchScanAgent({ doctor_name: DOCTOR.name, patient_name: 'Robert Johnson', scan_name: v.scan || 'Pre-op cardiac MRI', priority: v.priority || 'URGENT' }),
              },
            ]}
          />
        </div>
      )}

      {/* Shared modals */}
      <Modal
        open={showBook}
        onClose={() => setShowBook(false)}
        title="Book a surgery"
        subtitle="The patient is notified and emailed."
        footer={
          <>
            <Button variant="secondary" onClick={() => setShowBook(false)}>Cancel</Button>
            <Button form="book-form" type="submit" loading={saving} icon={CalendarPlus}>Book</Button>
          </>
        }
      >
        <form id="book-form" onSubmit={submitBooking} className="space-y-4">
          <Field label="Patient">
            <select className={inputClass} value={book.patient_id} onChange={(e) => setBook({ ...book, patient_id: e.target.value })}>
              {patients.map((p) => (
                <option key={p.id} value={p.id}>{p.first_name} {p.last_name} ({p.id})</option>
              ))}
              {patients.length === 0 && <option value="pat001">Robert Johnson (pat001)</option>}
            </select>
          </Field>
          <Field label="Procedure">
            <input required className={inputClass} placeholder="e.g. Coronary artery bypass graft" value={book.procedure_name} onChange={(e) => setBook({ ...book, procedure_name: e.target.value })} />
          </Field>
          <div className="grid grid-cols-2 gap-4">
            <Field label="When">
              <input required className={inputClass} placeholder="e.g. Tomorrow 10:30 AM" value={book.scheduled_time} onChange={(e) => setBook({ ...book, scheduled_time: e.target.value })} />
            </Field>
            <Field label="Theatre">
              <select className={inputClass} value={book.operating_theater} onChange={(e) => setBook({ ...book, operating_theater: e.target.value })}>
                {['OT #1', 'OT #2', 'OT #3', 'OT #4', 'OT #5'].map((o) => <option key={o}>{o}</option>)}
              </select>
            </Field>
          </div>
        </form>
      </Modal>

      <Modal
        open={showScan}
        onClose={() => setShowScan(false)}
        title="Order a diagnostic scan"
        subtitle="Goes straight to the lab queue; the patient gets visit instructions."
        footer={
          <>
            <Button variant="secondary" onClick={() => setShowScan(false)}>Cancel</Button>
            <Button form="scan-form" type="submit" loading={saving} icon={ScanLine}>Send to lab</Button>
          </>
        }
      >
        <form id="scan-form" onSubmit={submitScan} className="space-y-4">
          <Field label="Patient">
            <select className={inputClass} value={scan.patient_id} onChange={(e) => setScan({ ...scan, patient_id: e.target.value })}>
              {patients.map((p) => (
                <option key={p.id} value={p.id}>{p.first_name} {p.last_name} ({p.id})</option>
              ))}
              {patients.length === 0 && <option value="pat001">Robert Johnson (pat001)</option>}
            </select>
          </Field>
          <Field label="Scan or test">
            <input required className={inputClass} placeholder="e.g. Pre-op cardiac CT" value={scan.scan_name} onChange={(e) => setScan({ ...scan, scan_name: e.target.value })} />
          </Field>
          <Field label="Priority">
            <select className={inputClass} value={scan.priority} onChange={(e) => setScan({ ...scan, priority: e.target.value })}>
              <option value="ROUTINE">Routine</option>
              <option value="URGENT">Urgent</option>
              <option value="EMERGENCY">Emergency</option>
            </select>
          </Field>
        </form>
      </Modal>

      <AnesthesiaRiskModal isOpen={showAsa} onClose={() => setShowAsa(false)} patientName="Robert Johnson" onCompleteAssessment={() => setAsaDone(true)} />
    </AppShell>
  );
}

