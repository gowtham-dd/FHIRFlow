'use client';

import React, { useCallback, useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import { Activity, CheckCircle2, ClipboardList, FlaskConical, Inbox, Send, Sparkles, TestTube } from 'lucide-react';
import AppShell, { NavItem } from '@/components/AppShell';
import AgenticStudio from '@/components/AgenticStudio';
import ActivityLog from '@/components/ActivityLog';
import { Badge, Button, Card, CardHeader, EmptyState, Field, Modal, PageHeader, StatusBadge, Tabs, inputClass } from '@/components/ui';
import { ScanOrder, completeScanApi, fetchScans, submitLabResultApi } from '@/lib/api';

type Section = 'studio' | 'queue' | 'results' | 'activity';
const TECH_ID = 'LAB_TECH_01';

export default function LabPage() {
  const [section, setSection] = useState<Section>('studio');
  const [scans, setScans] = useState<ScanOrder[]>([]);
  const [filter, setFilter] = useState<'PENDING' | 'COMPLETED'>('PENDING');
  const [completing, setCompleting] = useState<ScanOrder | null>(null);
  const [findings, setFindings] = useState('');
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [form, setForm] = useState({ claim_id: 'CLM001', test_name: 'Pre-op ECG & troponin', result_value: '' });

  const load = useCallback(async () => {
    setScans(await fetchScans().catch(() => []));
  }, []);

  usePolling(load, 5000);

  const flash = (m: string) => {
    setToast(m);
    setTimeout(() => setToast(null), 3500);
  };

  const pending = scans.filter((s) => s.status === 'PENDING');
  const shown = scans.filter((s) => (filter === 'PENDING' ? s.status === 'PENDING' : s.status !== 'PENDING'));

  const complete = async () => {
    if (!completing) return;
    setBusy(true);
    try {
      await completeScanApi(completing.id, findings || 'Findings verified — within normal limits');
      flash(`${completing.scan_name} completed — the doctor's scorecard is updated.`);
      setCompleting(null);
      setFindings('');
      load();
    } finally {
      setBusy(false);
    }
  };

  const submitResult = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const res = await submitLabResultApi({ ...form, tech_id: TECH_ID });
      flash(res?.message || 'Result submitted — readiness updated.');
      setForm((f) => ({ ...f, result_value: '' }));
    } catch {
      flash('Could not submit — is the API server running?');
    } finally {
      setBusy(false);
    }
  };

  const nav: NavItem<Section>[] = [
    { id: 'studio', label: 'Agentic Studio', icon: Sparkles, hint: 'Ask the studio to work the queue for you' },
    { id: 'queue', label: 'Work queue', icon: Inbox, badge: pending.length, hint: 'Scan orders from doctors' },
    { id: 'results', label: 'Submit result', icon: Send, hint: 'Pre-op lab results for surgical claims' },
    { id: 'activity', label: 'Activity', icon: Activity, hint: 'What changed across departments' },
  ];

  return (
    <AppShell role="LAB_TECH" nav={nav} active={section} onNavigate={setSection}>
      {toast && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800 animate-fade-in">
          <CheckCircle2 className="h-4 w-4" /> {toast}
        </div>
      )}

      {section === 'studio' && (
        <AgenticStudio
          role="LAB_TECH"
          context={{ tech_id: TECH_ID }}
          onDataChanged={load}
          suggestions={[
            { label: "What's pending?", icon: Inbox, prompt: 'What scans are pending, most urgent first?' },
            { label: 'Complete a scan', icon: CheckCircle2, prompt: 'Complete the most urgent pending scan with findings: no acute abnormality, within normal limits.' },
            { label: 'Submit ECG result', icon: FlaskConical, prompt: 'Submit the pre-op ECG & troponin result for CLM001: normal sinus rhythm, troponin < 0.01 ng/mL.' },
            { label: 'Is CLM001 unblocked?', icon: ClipboardList, prompt: 'After my results, what is the readiness score for CLM001 and what is still pending?' },
          ]}
        />
      )}

      {section === 'queue' && (
        <div className="space-y-6">
          <PageHeader
            title="Work queue"
            subtitle="Orders arrive here the moment a doctor places them."
            actions={
              <Tabs
                value={filter}
                onChange={setFilter}
                items={[
                  { value: 'PENDING', label: `Pending (${pending.length})` },
                  { value: 'COMPLETED', label: 'Completed' },
                ]}
              />
            }
          />
          {shown.length === 0 ? (
            <Card>
              <EmptyState icon={TestTube} title={filter === 'PENDING' ? 'Queue is clear' : 'Nothing completed yet'} hint="New orders will show up here automatically." />
            </Card>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
              {shown.map((s) => (
                <Card key={s.id}>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold text-ink">{s.scan_name}</div>
                      <div className="text-[13px] text-zinc-500">{s.patient_name} · {s.body_part}</div>
                    </div>
                    <StatusBadge status={s.status === 'PENDING' ? s.priority : s.status} />
                  </div>
                  <div className="mt-3 text-[13px] text-zinc-500">Ordered by {s.uploaded_by || s.doctor_name}</div>
                  {s.result_summary && <div className="mt-3 rounded-lg bg-zinc-50 px-3 py-2 text-[13px] text-zinc-600">{s.result_summary}</div>}
                  {s.status === 'PENDING' && (
                    <Button className="mt-4 w-full" icon={CheckCircle2} onClick={() => setCompleting(s)}>
                      Enter findings
                    </Button>
                  )}
                </Card>
              ))}
            </div>
          )}
        </div>
      )}

      {section === 'results' && (
        <div className="max-w-2xl">
          <PageHeader title="Submit a lab result" subtitle="Updates the FHIR record and unblocks the doctor's readiness checklist." />
          <Card>
            <CardHeader icon={FlaskConical} title="Pre-op result" action={<Badge tone="brand">{TECH_ID}</Badge>} />
            <form onSubmit={submitResult} className="space-y-4">
              <Field label="Surgical case">
                <select className={inputClass} value={form.claim_id} onChange={(e) => setForm({ ...form, claim_id: e.target.value })}>
                  <option value="CLM001">CLM001 — Robert Johnson, CABG</option>
                  <option value="CLM002">CLM002 — Mary Smith, knee replacement</option>
                </select>
              </Field>
              <Field label="Test">
                <input required className={inputClass} value={form.test_name} onChange={(e) => setForm({ ...form, test_name: e.target.value })} />
              </Field>
              <Field label="Result" hint="Plain words are fine, e.g. 'Normal sinus rhythm, troponin < 0.01 ng/mL'">
                <textarea required rows={3} className={inputClass} value={form.result_value} onChange={(e) => setForm({ ...form, result_value: e.target.value })} />
              </Field>
              <div className="flex justify-end">
                <Button type="submit" icon={Send} loading={busy}>Submit result</Button>
              </div>
            </form>
          </Card>
        </div>
      )}

      {section === 'activity' && <ActivityLog showAudit={false} />}

      <Modal
        open={!!completing}
        onClose={() => setCompleting(null)}
        title={completing ? `Complete: ${completing.scan_name}` : ''}
        subtitle={completing ? `${completing.patient_name} · ordered by ${completing.doctor_name}` : ''}
        footer={
          <>
            <Button variant="secondary" onClick={() => setCompleting(null)}>Cancel</Button>
            <Button icon={CheckCircle2} loading={busy} onClick={complete}>Mark complete</Button>
          </>
        }
      >
        <Field label="Findings">
          <textarea rows={4} className={inputClass} placeholder="e.g. No acute abnormality. LVEF 55%." value={findings} onChange={(e) => setFindings(e.target.value)} />
        </Field>
      </Modal>
    </AppShell>
  );
}
