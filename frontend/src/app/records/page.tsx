'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, Download, Eye, FileText, Lock, Search, Upload } from 'lucide-react';
import { AuthUser, authFetch, getStoredUser, loginDemoUser } from '@/lib/auth';
import PatientVisitHub from '@/components/fhirflow/PatientVisitHub';
import { Button, Card, CardHeader, EmptyState, inputClass } from '@/components/ui';
import { Consent, RegistryPatient, ReportSummary, api, fmtTime, openReportFile, post } from '@/lib/fhirflow';

const DEMO_ROLES = [
  { id: 'pat001', label: 'Patient (Robert Johnson)' },
  { id: 'doc001', label: 'Doctor (Dr. Jenkins)' },
  { id: 'doc002', label: 'Doctor at another hospital' },
  { id: 'lab001', label: 'Lab Tech' },
];

export default function RecordsPage() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    const current = getStoredUser();
    Promise.resolve(current || loginDemoUser('pat001')).then(setUser).catch((e) => setMsg(String(e)));
  }, []);

  const switchRole = async (id: string) => {
    setMsg(null);
    setUser(await loginDemoUser(id));
  };

  return (
    <div className="min-h-screen bg-zinc-50 px-6 py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        <div>
          <Link href="/login" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900">
            <ArrowLeft className="h-4 w-4" /> Workspaces
          </Link>
          <h1 className="mt-1 text-2xl font-semibold text-zinc-900">PSID-03 · Consent-Based Patient Record Exchange</h1>
          <p className="text-sm text-zinc-500">Signed in as <b>{user?.name}</b> ({user?.role}, {user?.tenant_id})</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {DEMO_ROLES.map((r) => (
              <button key={r.id} onClick={() => switchRole(r.id)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${user?.user_id === r.id ? 'bg-zinc-900 text-white' : 'bg-white hover:bg-zinc-100'}`}>
                {r.label}
              </button>
            ))}
          </div>
        </div>
        {msg && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">{msg}</div>}
        {user?.role === 'PATIENT' && <PatientRecords user={user} />}
        {user && ['DOCTOR', 'LAB_TECH', 'PHARMACIST'].includes(user.role) && <ClinicianRecords key={user.user_id} user={user} />}
      </div>
    </div>
  );
}

function PatientRecords({ user }: { user: AuthUser }) {
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string | null>(null);

  const upload = async () => {
    setStatus(null);
    try {
      if (file) {
        const fd = new FormData();
        fd.append('patient_id', user.user_id);
        fd.append('title', title);
        fd.append('report_type', 'LAB');
        fd.append('notes', text);
        fd.append('file', file);
        const res = await authFetch('/api/reports/upload-file', { method: 'POST', body: fd });
        if (!res.ok) throw new Error((await res.json()).detail);
      } else {
        await post('/api/reports/upload', { patient_id: user.user_id, title, raw_text: text, report_type: 'LAB' });
      }
      setTitle('');
      setText('');
      setFile(null);
      setStatus('Uploaded and summarized. Only you can see it until you approve a doctor.');
    } catch (e) {
      setStatus((e as Error).message);
    }
  };

  const exportFhir = async () => {
    const bundle = await api<object>(`/api/fhir/Patient/${user.user_id}/$everything`);
    const url = URL.createObjectURL(new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/fhir+json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${user.user_id}-fhir-bundle.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader icon={Upload} title="Add a report from another hospital or lab" subtitle="PDF or photo; the original is kept and summarized"
          action={<Button size="sm" variant="secondary" icon={Download} onClick={exportFhir}>Download my FHIR record</Button>} />
        <div className="grid gap-2 sm:grid-cols-2">
          <input className={inputClass} placeholder="Title (e.g. HbA1c — Apollo Labs)" value={title} onChange={(e) => setTitle(e.target.value)} />
          <input className={inputClass} type="file" accept=".pdf,.png,.jpg,.jpeg,.webp,.txt" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          <textarea className={`${inputClass} sm:col-span-2`} rows={2} placeholder="Optional notes / report text" value={text} onChange={(e) => setText(e.target.value)} />
        </div>
        <div className="mt-3 flex items-center gap-3">
          <Button disabled={!title || (!file && !text)} onClick={upload}>Upload</Button>
          {status && <span className="text-sm text-zinc-600">{status}</span>}
        </div>
      </Card>
      <PatientVisitHub />
    </div>
  );
}

function ClinicianRecords({ user }: { user: AuthUser }) {
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState<RegistryPatient[]>([]);
  const [patientId, setPatientId] = useState('');
  const [q, setQ] = useState('');
  const [reports, setReports] = useState<ReportSummary[] | null>(null);
  const [consents, setConsents] = useState<Consent[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [upTitle, setUpTitle] = useState('');
  const [upFile, setUpFile] = useState<File | null>(null);

  useEffect(() => {
    if (query.trim().length < 2) return;
    const t = setTimeout(() => {
      api<{ patients: RegistryPatient[] }>(`/api/registry/patients?q=${encodeURIComponent(query)}`)
        .then((r) => setMatches(r.patients)).catch(() => setMatches([]));
    }, 250);
    return () => clearTimeout(t);
  }, [query]);

  const search = async (pid = patientId) => {
    if (!pid) return;
    setMsg(null);
    try {
      const r = await api<{ reports: ReportSummary[] }>(`/api/reports/search?patient_id=${encodeURIComponent(pid)}&q=${encodeURIComponent(q)}`);
      setReports(r.reports);
      const c = await api<{ consents: Consent[] }>(`/api/consents?patient_id=${encodeURIComponent(pid)}`);
      setConsents(c.consents.filter((x) => x.status === 'ACTIVE'));
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const requestAccess = async () => {
    try {
      await post('/api/consent-requests', { patient_id: patientId, purpose: 'Clinical consultation', duration_hours: 24 });
      setMsg('Request sent. The patient approves or denies it in their FHIRFlow app (WhatsApp alert sent).');
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const uploadForPatient = async () => {
    if (!upFile) return;
    const fd = new FormData();
    fd.append('patient_id', patientId);
    fd.append('title', upTitle);
    fd.append('report_type', 'LAB');
    fd.append('file', upFile);
    const res = await authFetch('/api/reports/upload-file', { method: 'POST', body: fd });
    const body = await res.json();
    setMsg(res.ok ? `Uploaded ${body.title}; patient notified.` : body.detail);
    if (res.ok) {
      setUpTitle('');
      setUpFile(null);
      search();
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader icon={Search} title="Find a patient" subtitle="Search works on one patient at a time; you only see reports they shared with you" />
        <div className="relative">
          <input className={inputClass} placeholder="Name, patient ID or phone (your hospital's registry)" value={query} onChange={(e) => setQuery(e.target.value)} />
          {query.trim().length >= 2 && matches.length > 0 && (
            <ul className="absolute z-10 mt-1 w-full rounded-lg border bg-white shadow">
              {matches.map((m) => (
                <li key={m.id}>
                  <button className="w-full px-3 py-2 text-left text-sm hover:bg-zinc-50" onClick={() => { setPatientId(m.id); setQuery(m.name); setMatches([]); search(m.id); }}>
                    {m.name} <span className="text-xs text-zinc-500">· {m.id}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="mt-2 flex gap-2">
          <input className={inputClass} placeholder="…or type a patient ID from another hospital (e.g. pat001)" value={patientId} onChange={(e) => setPatientId(e.target.value)} />
          <input className={inputClass} placeholder="Keyword in summaries (optional)" value={q} onChange={(e) => setQ(e.target.value)} />
          <Button icon={Search} disabled={!patientId} onClick={() => search()}>Search</Button>
        </div>
        {msg && <p className="mt-3 rounded-lg bg-zinc-100 px-3 py-2 text-sm text-zinc-700">{msg}</p>}
      </Card>

      {patientId && reports !== null && (
        <Card>
          <CardHeader icon={Lock} title={`Reports of ${patientId}`}
            subtitle={consents.length ? `Access until ${fmtTime(consents[0].expires_at)}` : 'No active consent from this patient'}
            action={user.role !== 'LAB_TECH' && consents.length === 0 ? <Button size="sm" onClick={requestAccess}>Request access</Button> : undefined} />
          {reports.length === 0 ? <EmptyState icon={FileText} title="Nothing visible" hint="Reports appear here once the patient approves your request." /> : (
            <ul className="divide-y divide-zinc-100">
              {reports.map((r) => (
                <li key={r.id} className="flex items-start justify-between gap-3 py-3">
                  <div>
                    <div className="text-sm font-medium text-ink">{r.title} <span className="text-xs text-zinc-400">{r.report_type} · {fmtTime(r.created_at)}</span></div>
                    <p className="text-sm text-zinc-600">{r.ai_summary}</p>
                    <p className="text-xs text-zinc-400">Keywords: {r.keywords}</p>
                  </div>
                  {r.has_file && <Button size="sm" variant="secondary" icon={Eye} onClick={() => openReportFile(r.id).catch((e) => setMsg(e.message))}>Original</Button>}
                </li>
              ))}
            </ul>
          )}
        </Card>
      )}

      {user.role === 'LAB_TECH' && patientId && (
        <Card>
          <CardHeader icon={Upload} title={`Upload a report for ${patientId}`} subtitle="Stored with the original file; patient is notified" />
          <div className="flex flex-wrap gap-2">
            <input className={inputClass} placeholder="Report title" value={upTitle} onChange={(e) => setUpTitle(e.target.value)} />
            <input className={inputClass} type="file" accept=".pdf,.png,.jpg,.jpeg,.webp,.txt" onChange={(e) => setUpFile(e.target.files?.[0] || null)} />
            <Button disabled={!upTitle || !upFile} onClick={uploadForPatient}>Upload</Button>
          </div>
        </Card>
      )}
    </div>
  );
}
