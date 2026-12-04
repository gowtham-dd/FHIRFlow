'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, FileText, Lock, Search, ShieldCheck, Upload } from 'lucide-react';
import { authFetch, getStoredUser, loginDemoUser, AuthUser } from '@/lib/auth';

interface ReportItem {
  id: string;
  patient_id: string;
  report_type: string;
  title: string;
  ai_summary: string;
  keywords: string;
  consent_id?: string;
  created_at: string;
}

interface ConsentItem {
  id: string;
  patient_id: string;
  grantee_id: string;
  grantee_role: string;
  report_ids: string[];
  purpose: string;
  status: string;
  expires_at: string;
}

interface AuditItem {
  id: number;
  agent_id: string;
  role: string;
  action: string;
  target_resource: string;
  status: string;
  reasoning: string;
  timestamp: string;
}

export default function RecordsExchangePage() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [query, setQuery] = useState('');
  const [reports, setReports] = useState<ReportItem[]>([]);
  const [consents, setConsents] = useState<ConsentItem[]>([]);
  const [audits, setAudits] = useState<AuditItem[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Upload form
  const [title, setTitle] = useState('HbA1c & Lipid Profile');
  const [reportType, setReportType] = useState('LAB');
  const [rawText, setRawText] = useState(
    'Patient Aarav Sharma. HbA1c: 8.4% (Elevated, poorly controlled diabetes). LDL Cholesterol: 142 mg/dL. Hemoglobin: 11.8 g/dL.'
  );
  const [reportFile, setReportFile] = useState<File | null>(null);

  // Detail & FHIR modal state
  const [activeDetail, setActiveDetail] = useState<Record<string, unknown> | null>(null);
  const [fhirBundle, setFhirBundle] = useState<Record<string, unknown> | null>(null);

  // Consent form
  const [granteeId, setGranteeId] = useState('doc001');
  const [durationHours, setDurationHours] = useState(24);
  const [selectedReportId, setSelectedReportId] = useState('*');

  const loadAll = async (activeQuery = query) => {
    const [repRes, conRes, audRes] = await Promise.all([
      authFetch(`/api/reports/search?q=${encodeURIComponent(activeQuery)}`),
      authFetch('/api/consents?patient_id=pat001'),
      authFetch('/api/records/audit?limit=15'),
    ]);
    if (repRes.ok) {
      const d = await repRes.json();
      setReports(d.reports || []);
    }
    if (conRes.ok) {
      const d = await conRes.json();
      setConsents(d.consents || []);
    }
    if (audRes.ok) {
      const d = await audRes.json();
      setAudits(d.audit_events || []);
    }
  };

  useEffect(() => {
    const init = async () => {
      let current = getStoredUser();
      if (!current) {
        current = await loginDemoUser('pat001', 'demo');
      }
      setUser(current);
      await loadAll('');
    };
    init().catch((e) => setStatusMsg(String(e)));
  }, []);

  const switchRole = async (userId: string) => {
    const next = await loginDemoUser(userId, 'demo');
    setUser(next);
    setStatusMsg(`Switched session to ${next.name} (${next.role})`);
    await loadAll(query);
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    let res: Response;
    if (reportFile) {
      const fd = new FormData();
      fd.append('patient_id', 'pat001');
      fd.append('report_type', reportType);
      fd.append('title', title);
      fd.append('notes', rawText);
      fd.append('file', reportFile);
      res = await authFetch('/api/reports/upload-file', { method: 'POST', body: fd });
    } else {
      res = await authFetch('/api/reports/upload', {
        method: 'POST',
        body: JSON.stringify({
          patient_id: 'pat001',
          report_type: reportType,
          title,
          raw_text: rawText,
        }),
      });
    }
    if (res.ok) {
      setStatusMsg('Report uploaded, PII-scrubbed, summarized, and indexed for FTS5 search.');
      setReportFile(null);
      await loadAll(query);
    } else {
      const err = await res.json().catch(() => ({}));
      setStatusMsg(err.detail || 'Upload failed');
    }
  };

  const handleViewDetail = async (reportId: string) => {
    const res = await authFetch(`/api/reports/${reportId}`);
    if (res.ok) {
      const d = await res.json();
      setActiveDetail(d);
      setFhirBundle(null);
      await loadAll(query);
    } else {
      const err = await res.json().catch(() => ({}));
      setStatusMsg(err.detail || 'Access denied by consent gate');
      await loadAll(query);
    }
  };

  const handleExportFhir = async () => {
    const res = await authFetch('/api/fhir/Patient/pat001/$everything');
    if (res.ok) {
      const b = await res.json();
      setFhirBundle(b);
      setActiveDetail(null);
    }
  };

  const handleGrantConsent = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await authFetch('/api/consents', {
      method: 'POST',
      body: JSON.stringify({
        grantee_id: granteeId,
        grantee_role: 'DOCTOR',
        report_ids: [selectedReportId || '*'],
        duration_hours: Number(durationHours),
        purpose: 'OPD Specialist Consultation',
      }),
    });
    if (res.ok) {
      setStatusMsg(`Time-limited consent granted to ${granteeId} for ${durationHours}h.`);
      await loadAll(query);
    } else {
      const err = await res.json().catch(() => ({}));
      setStatusMsg(err.detail || 'Consent grant failed (switch to Patient role pat001)');
    }
  };

  const handleRevoke = async (consentId: string) => {
    const res = await authFetch(`/api/consents/${consentId}/revoke`, { method: 'POST' });
    if (res.ok) {
      setStatusMsg(`Consent ${consentId} revoked immediately.`);
      await loadAll(query);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-50 px-6 py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <Link href="/login" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900">
              <ArrowLeft className="h-4 w-4" /> Workspaces
            </Link>
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              PSID-03 · Consent-Based Patient Record Exchange
            </h1>
            <p className="text-sm text-zinc-500">
              Active User: <span className="font-medium text-zinc-900">{user?.name} ({user?.role})</span>
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => switchRole('pat001')} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100">
              Act as Patient (pat001)
            </button>
            <button onClick={() => switchRole('doc001')} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100">
              Act as Doctor (doc001)
            </button>
            <button onClick={() => switchRole('doc002')} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100">
              Act as Unconsented Doctor (doc002)
            </button>
            <button onClick={() => switchRole('lab001')} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100">
              Act as Lab Tech (lab001)
            </button>
          </div>
        </div>

        {statusMsg && (
          <div className="rounded-xl border border-teal-200 bg-teal-50 px-4 py-2.5 text-sm text-teal-800">
            {statusMsg}
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Upload & Auto-Summary */}
          <form onSubmit={handleUpload} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <Upload className="h-4 w-4 text-teal-600" /> Upload Report (Auto-Summarized & Indexed)
            </div>
            <div className="grid grid-cols-3 gap-2">
              <input
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Report Title"
                className="col-span-2 rounded-lg border px-3 py-2 text-sm"
                required
              />
              <select value={reportType} onChange={(e) => setReportType(e.target.value)} className="rounded-lg border px-2 py-2 text-sm">
                <option value="LAB">LAB</option>
                <option value="IMAGING">IMAGING</option>
                <option value="DISCHARGE">DISCHARGE</option>
              </select>
            </div>
            <textarea
              value={rawText}
              onChange={(e) => setRawText(e.target.value)}
              rows={2}
              className="w-full rounded-lg border px-3 py-2 text-sm"
              placeholder="Paste lab findings or optional notes..."
            />
            <div className="rounded-lg border border-dashed border-zinc-300 bg-zinc-50 p-2.5 text-xs space-y-1">
              <div className="font-medium text-zinc-700">Optional: Upload PDF or Scanned Report Image (Gemini 3.8 Flash OCR)</div>
              <input type="file" accept=".pdf,image/*" onChange={(e) => setReportFile(e.target.files?.[0] || null)} className="w-full text-[11px]" />
            </div>
            <button type="submit" className="rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-700">
              Upload & Generate Summary
            </button>
          </form>

          {/* Grant Time-Limited Consent */}
          <form onSubmit={handleGrantConsent} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <Lock className="h-4 w-4 text-teal-600" /> Grant Time-Limited Access (Patient Only)
            </div>
            <div className="grid grid-cols-3 gap-2">
              <input
                value={granteeId}
                onChange={(e) => setGranteeId(e.target.value)}
                placeholder="Doctor ID (e.g. doc001)"
                className="rounded-lg border px-3 py-2 text-sm"
              />
              <input
                value={selectedReportId}
                onChange={(e) => setSelectedReportId(e.target.value)}
                placeholder="Report ID or *"
                className="rounded-lg border px-3 py-2 text-sm"
              />
              <input
                type="number"
                min={1}
                value={durationHours}
                onChange={(e) => setDurationHours(Number(e.target.value))}
                placeholder="Hours"
                className="rounded-lg border px-3 py-2 text-sm"
              />
            </div>
            <button type="submit" className="rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-800">
              Grant Consent
            </button>

            <div className="space-y-2 pt-2">
              {consents.map((c) => (
                <div key={c.id} className="flex items-center justify-between rounded-lg border bg-zinc-50 px-3 py-2 text-xs">
                  <div>
                    <span className="font-semibold">{c.grantee_id}</span> · Scope: {c.report_ids.join(', ')} ·{' '}
                    <span className={c.status === 'ACTIVE' ? 'text-emerald-700 font-semibold' : 'text-rose-600 font-semibold'}>
                      {c.status}
                    </span>
                  </div>
                  {c.status === 'ACTIVE' && (
                    <button type="button" onClick={() => handleRevoke(c.id)} className="rounded bg-rose-600 px-2 py-1 text-white hover:bg-rose-700">
                      Revoke
                    </button>
                  )}
                </div>
              ))}
            </div>
          </form>
        </div>

        {/* Searchable Summaries */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <FileText className="h-4 w-4 text-teal-600" /> Search Consented Reports by Auto-Generated Summary
            </div>
            <div className="flex gap-2">
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search summaries (e.g. HbA1c, anemia)..."
                className="w-64 rounded-lg border px-3 py-1.5 text-sm"
              />
              <button onClick={() => loadAll(query)} className="inline-flex items-center gap-1 rounded-lg bg-teal-600 px-3 py-1.5 text-sm text-white">
                <Search className="h-3.5 w-3.5" /> Search
              </button>
              <button onClick={handleExportFhir} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100">
                Export FHIR Bundle
              </button>
            </div>
          </div>
          {reports.length === 0 ? (
            <p className="text-sm text-zinc-500">No consented reports visible for {user?.user_id} matching this query.</p>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {reports.map((r) => (
                <div key={r.id} className="rounded-xl border border-zinc-200 p-4">
                  <div className="flex items-center justify-between text-xs text-zinc-500">
                    <span>{r.id} · {r.report_type}</span>
                    <span>Consent: {r.consent_id}</span>
                  </div>
                  <h3 className="mt-1 font-semibold text-zinc-900">{r.title}</h3>
                  <p className="mt-1 text-sm text-zinc-700">{r.ai_summary}</p>
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <p className="text-xs text-zinc-500">Keywords: {r.keywords}</p>
                    <button onClick={() => handleViewDetail(r.id)} className="text-xs font-semibold text-teal-700 hover:underline">
                      View Full &amp; FHIR →
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {(activeDetail || fhirBundle) && (
            <div className="rounded-xl border border-teal-200 bg-zinc-900 p-4 text-xs text-emerald-300 space-y-2">
              <div className="flex items-center justify-between text-white">
                <span className="font-semibold">
                  {activeDetail ? `Full Report & FHIR DiagnosticReport (${String(activeDetail.id)})` : 'FHIR R4 Patient/$everything Bundle'}
                </span>
                <button onClick={() => { setActiveDetail(null); setFhirBundle(null); }} className="rounded bg-zinc-700 px-2 py-0.5 text-[11px]">
                  Close
                </button>
              </div>
              <pre className="max-h-72 overflow-auto">{JSON.stringify(activeDetail || fhirBundle, null, 2)}</pre>
            </div>
          )}
        </div>

        {/* Immutable Audit Trail */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2 font-semibold text-zinc-900">
            <ShieldCheck className="h-4 w-4 text-teal-600" /> FHIR AuditEvent Access Log
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b text-zinc-500">
                <tr>
                  <th className="py-2">Actor</th>
                  <th className="py-2">Action</th>
                  <th className="py-2">Resource</th>
                  <th className="py-2">Status</th>
                  <th className="py-2">Reason</th>
                </tr>
              </thead>
              <tbody>
                {audits.map((a) => (
                  <tr key={a.id} className="border-b last:border-0">
                    <td className="py-2 font-medium">{a.agent_id} ({a.role})</td>
                    <td className="py-2">{a.action}</td>
                    <td className="py-2">{a.target_resource}</td>
                    <td className={`py-2 font-semibold ${a.status === 'DENIED' ? 'text-rose-600' : 'text-emerald-700'}`}>{a.status}</td>
                    <td className="py-2 text-zinc-600">{a.reasoning}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}

