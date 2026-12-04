'use client';

import React, { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import {
  Activity,
  ArrowLeft,
  Bell,
  Clock,
  Cpu,
  Database,
  RefreshCw,
  Users,
} from 'lucide-react';
import { authFetch, getStoredUser, loginDemoUser, AuthUser } from '@/lib/auth';

interface DoctorState {
  doctor_id: string;
  department: string;
  avg_consult_mins: number;
  delay_mins: number;
  available: number;
}

interface TokenItem {
  id: string;
  token_number: string;
  patient_id: string;
  patient_name: string;
  doctor_id: string;
  department: string;
  visit_type: string;
  status: string;
  predicted_wait_mins: number;
  reassigned_from_doctor_id?: string;
}

interface ModelInfo {
  version: string;
  model_type?: string;
  training_rows: number;
  val_rmse_mins: number;
  notes?: string;
}

interface EtlStats {
  total_visits: number;
  avg_actual_wait: number;
  avg_actual_consult: number;
}

interface AlertItem {
  id: string;
  patient_id: string;
  title: string;
  message: string;
  type: string;
  created_at: string;
}

export default function OpdQueuePage() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [doctors, setDoctors] = useState<DoctorState[]>([]);
  const [tokens, setTokens] = useState<TokenItem[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [etlStats, setEtlStats] = useState<EtlStats | null>(null);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [deptFilter, setDeptFilter] = useState<string>('ALL');
  const [msg, setMsg] = useState<string | null>(null);
  const [busyEtl, setBusyEtl] = useState(false);

  const [patientName, setPatientName] = useState('Aarav Sharma');
  const [doctorId, setDoctorId] = useState('doc001');
  const [visitType, setVisitType] = useState('WALK_IN');

  const loadQueue = async () => {
    const res = await authFetch('/api/opd/queue');
    if (res.ok) {
      const d = await res.json();
      setDoctors(d.doctors || []);
      setTokens(d.tokens || []);
      setModelInfo(d.model_info || null);
      setEtlStats(d.etl_stats || null);
      setAlerts(d.recent_alerts || []);
    }
  };

  useEffect(() => {
    const init = async () => {
      let current = getStoredUser();
      if (!current || !['RECEPTIONIST', 'ADMIN', 'DOCTOR', 'PATIENT'].includes(current.role)) {
        current = await loginDemoUser('recep001', 'demo');
      }
      setUser(current);
      await loadQueue();
    };
    init().catch((e) => setMsg(String(e)));
  }, []);

  const doctorDept = useMemo(() => {
    const found = doctors.find((d) => d.doctor_id === doctorId);
    return found?.department || 'Cardiology';
  }, [doctors, doctorId]);

  const waitingTokens = useMemo(() => tokens.filter((t) => t.status === 'WAITING'), [tokens]);

  const avgPredictedWait = useMemo(() => {
    if (waitingTokens.length === 0) return 0;
    const sum = waitingTokens.reduce((acc, t) => acc + (t.predicted_wait_mins || 0), 0);
    return Math.round(sum / waitingTokens.length);
  }, [waitingTokens]);

  const filteredTokens = useMemo(() => {
    if (deptFilter === 'ALL') return tokens;
    return tokens.filter((t) => t.department === deptFilter);
  }, [tokens, deptFilter]);

  const handleIssueToken = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await authFetch('/api/opd/tokens', {
      method: 'POST',
      body: JSON.stringify({
        patient_id: 'pat001',
        patient_name: patientName,
        doctor_id: doctorId,
        department: doctorDept,
        visit_type: visitType,
        patient_phone: '+91-9876543210',
      }),
    });
    if (res.ok) {
      const t = await res.json();
      setMsg(`Issued ${t.token_number} (${t.visit_type}) · Estimated wait: ${t.predicted_wait_mins} mins · WhatsApp alert sent.`);
      await loadQueue();
    }
  };

  const handleSimulateEtl = async () => {
    setBusyEtl(true);
    try {
      const res = await authFetch('/api/opd/etl/simulate', {
        method: 'POST',
        body: JSON.stringify({ batch_size: 8 }),
      });
      if (res.ok) {
        const d = await res.json();
        setMsg(
          `HMS ETL ingested ${d.ingested_rows} completed visits (total ${d.total_etl_rows}). Promoted ${d.promoted_model} (Val RMSE: ${d.val_rmse_mins}m) & refreshed ETAs.`
        );
        await loadQueue();
      }
    } finally {
      setBusyEtl(false);
    }
  };

  const handleTriggerDelay = async (docId: string, delayMins: number) => {
    const res = await authFetch(`/api/opd/doctors/${docId}/delay`, {
      method: 'POST',
      body: JSON.stringify({ delay_mins: delayMins }),
    });
    if (res.ok) {
      const d = await res.json();
      setMsg(`Reported ${delayMins}m delay for ${docId}. Auto-rebalanced ${d.rebalanced_count} walk-in token(s) & alerted patients.`);
      await loadQueue();
    }
  };

  const handleStatus = async (tokenId: string, status: string) => {
    const res = await authFetch(`/api/opd/tokens/${tokenId}/status`, {
      method: 'POST',
      body: JSON.stringify({ status }),
    });
    if (res.ok) {
      if (status === 'COMPLETED') {
        setMsg(`Completed token ${tokenId} — visit logged to Continuous ETL & doctor avg consult duration updated.`);
      }
      await loadQueue();
    }
  };

  return (
    <div className="min-h-screen bg-zinc-50 px-6 py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <Link href="/login" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900">
              <ArrowLeft className="h-4 w-4" /> Workspaces
            </Link>
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              PSID-01 · Smart OPD Queue Intelligence Platform
            </h1>
            <p className="text-xs text-zinc-500">
              Signed in as {user?.name} ({user?.role}) · Mode A (HMS ETL Simulation) + Mode B (Live OPD Queue) · ML Stub Ready
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={handleSimulateEtl}
              disabled={busyEtl}
              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-60"
            >
              <Database className="h-3.5 w-3.5" /> {busyEtl ? 'Ingesting...' : 'Simulate HMS ETL Batch + Retrain Stub'}
            </button>
            <button
              onClick={loadQueue}
              className="inline-flex items-center gap-1.5 rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          </div>
        </div>

        {msg && <div className="rounded-xl border border-violet-200 bg-violet-50 px-4 py-2.5 text-sm text-violet-900">{msg}</div>}

        {/* KPI Strip */}
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Users className="h-3.5 w-3.5 text-violet-600" /> Waiting in Queue</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">{waitingTokens.length}</div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Clock className="h-3.5 w-3.5 text-violet-600" /> Avg Predicted Wait</div>
            <div className="mt-1 text-2xl font-semibold text-violet-700">{avgPredictedWait} mins</div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Activity className="h-3.5 w-3.5 text-emerald-600" /> ETL Visits Ingested</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">{etlStats?.total_visits ?? 0}</div>
            <div className="text-[11px] text-zinc-500">Avg consult: {etlStats?.avg_actual_consult ?? 0}m</div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Cpu className="h-3.5 w-3.5 text-amber-600" /> Active ML Model Stub</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">{modelInfo?.version ?? 'v1.0-stub'}</div>
            <div className="text-[11px] text-zinc-500">Val RMSE: {modelInfo?.val_rmse_mins ?? 3.8} mins</div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Issue Token (Mode B) */}
          <form onSubmit={handleIssueToken} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <Users className="h-4 w-4 text-violet-600" /> Check-In Patient (Mode B)
            </div>
            <input
              value={patientName}
              onChange={(e) => setPatientName(e.target.value)}
              placeholder="Patient Name"
              className="w-full rounded-lg border px-3 py-2 text-sm"
              required
            />
            <div className="grid grid-cols-2 gap-2">
              <select value={doctorId} onChange={(e) => setDoctorId(e.target.value)} className="rounded-lg border px-2 py-2 text-sm">
                {doctors.map((d) => (
                  <option key={d.doctor_id} value={d.doctor_id}>
                    {d.doctor_id} ({d.department})
                  </option>
                ))}
              </select>
              <select value={visitType} onChange={(e) => setVisitType(e.target.value)} className="rounded-lg border px-2 py-2 text-sm">
                <option value="WALK_IN">WALK_IN</option>
                <option value="BOOKED">BOOKED</option>
              </select>
            </div>
            <button type="submit" className="w-full rounded-lg bg-violet-600 px-4 py-2 text-sm font-medium text-white hover:bg-violet-700">
              Issue Token &amp; Send WhatsApp Alert
            </button>
          </form>

          {/* Doctor Delay & Auto-Rebalance */}
          <div className="lg:col-span-2 rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex items-center gap-2 font-semibold text-zinc-900">
              <Clock className="h-4 w-4 text-violet-600" /> Doctor Workload &amp; Automatic Rebalancing
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {doctors.map((d) => {
                const qLen = tokens.filter((t) => t.doctor_id === d.doctor_id && t.status === 'WAITING').length;
                return (
                  <div key={d.doctor_id} className="flex items-center justify-between rounded-xl border bg-zinc-50 p-3 text-xs">
                    <div>
                      <div className="font-semibold text-zinc-900">{d.doctor_id} · {d.department}</div>
                      <div className="text-zinc-600">
                        Waiting: <strong>{qLen}</strong> · Avg {d.avg_consult_mins}m · Delay: <strong className={d.delay_mins > 15 ? 'text-rose-600' : ''}>{d.delay_mins}m</strong>
                      </div>
                    </div>
                    <div className="flex gap-1">
                      <button
                        onClick={() => handleTriggerDelay(d.doctor_id, 25)}
                        className="rounded bg-amber-600 px-2 py-1 text-white hover:bg-amber-700"
                      >
                        +25m Delay
                      </button>
                      <button
                        onClick={() => handleTriggerDelay(d.doctor_id, 0)}
                        className="rounded border bg-white px-2 py-1 hover:bg-zinc-100"
                      >
                        Reset
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Live Queue + SMS/WhatsApp Alerts */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <div className="lg:col-span-2 rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-semibold text-zinc-900">Live OPD Token Queue</h2>
              <select
                value={deptFilter}
                onChange={(e) => setDeptFilter(e.target.value)}
                className="rounded-lg border px-2.5 py-1 text-xs"
              >
                <option value="ALL">All Departments</option>
                <option value="Cardiology">Cardiology</option>
                <option value="Orthopedics">Orthopedics</option>
                <option value="General Medicine">General Medicine</option>
              </select>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b text-zinc-500">
                  <tr>
                    <th className="py-2">Token</th>
                    <th className="py-2">Patient</th>
                    <th className="py-2">Type</th>
                    <th className="py-2">Doctor</th>
                    <th className="py-2">ETA</th>
                    <th className="py-2">Status</th>
                    <th className="py-2">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTokens.map((t) => (
                    <tr key={t.id} className="border-b last:border-0">
                      <td className="py-2 font-semibold">{t.token_number}</td>
                      <td className="py-2">{t.patient_name}</td>
                      <td className="py-2">
                        <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${t.visit_type === 'BOOKED' ? 'bg-sky-100 text-sky-800' : 'bg-zinc-100 text-zinc-700'}`}>
                          {t.visit_type}
                        </span>
                      </td>
                      <td className="py-2">
                        {t.doctor_id}
                        {t.reassigned_from_doctor_id && (
                          <span className="ml-1 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">
                            from {t.reassigned_from_doctor_id}
                          </span>
                        )}
                      </td>
                      <td className="py-2 font-semibold text-violet-700">
                        {t.status === 'WAITING' ? `${t.predicted_wait_mins}m` : '—'}
                      </td>
                      <td className="py-2 font-medium">{t.status}</td>
                      <td className="py-2 space-x-1 whitespace-nowrap">
                        {t.status === 'WAITING' && (
                          <>
                            <button onClick={() => handleStatus(t.id, 'CALLED')} className="rounded bg-violet-600 px-2 py-1 text-white">
                              Call
                            </button>
                            <button onClick={() => handleStatus(t.id, 'NO_SHOW')} className="rounded border px-2 py-1 text-zinc-600">
                              No-Show
                            </button>
                          </>
                        )}
                        {t.status === 'CALLED' && (
                          <button onClick={() => handleStatus(t.id, 'IN_CONSULTATION')} className="rounded bg-sky-600 px-2 py-1 text-white">
                            Start
                          </button>
                        )}
                        {(t.status === 'CALLED' || t.status === 'IN_CONSULTATION') && (
                          <button onClick={() => handleStatus(t.id, 'COMPLETED')} className="rounded bg-emerald-600 px-2 py-1 text-white">
                            Complete
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Live SMS / WhatsApp Patient Alerts */}
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <Bell className="h-4 w-4 text-emerald-600" /> SMS / WhatsApp Patient Alerts
            </div>
            {alerts.length === 0 ? (
              <p className="text-xs text-zinc-500">Issue, call, or rebalance a token to see patient alerts here.</p>
            ) : (
              <div className="space-y-2 max-h-80 overflow-y-auto">
                {alerts.map((a) => (
                  <div key={a.id} className="rounded-xl border border-emerald-100 bg-emerald-50/60 p-3 text-xs">
                    <div className="font-semibold text-emerald-900">{a.title}</div>
                    <div className="mt-0.5 text-zinc-700">{a.message}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
