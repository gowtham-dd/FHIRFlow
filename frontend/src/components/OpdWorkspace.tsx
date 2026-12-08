'use client';

import React, { useEffect, useMemo, useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import { RegistryPatient, api, post } from '@/lib/fhirflow';
import Link from 'next/link';
import {
  Activity,
  ArrowLeft,
  Bell,
  Clock,
  Cpu,
  Database,
  PhoneCall,
  RefreshCw,
  Shuffle,
  UserPlus,
  Users,
} from 'lucide-react';
import { authFetch, getStoredUser, loginDemoUser, AuthUser } from '@/lib/auth';

interface DoctorState {
  doctor_id: string;
  doctor_name?: string;
  department: string;
  avg_consult_mins: number;
  delay_mins: number;
  available: number;
}

interface WaitFactor {
  key: string;
  factor: string;
  impact_mins: number;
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
  people_ahead?: number;
  doctor_delay_mins?: number;
  wait_factors?: WaitFactor[];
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

interface Proposal {
  id: string;
  from_doctor_id: string;
  from_doctor_name?: string;
  to_doctor_id: string;
  to_doctor_name?: string;
  delay_mins: number;
  tokens: { token_id: string; token_number: string; patient_name: string; current_wait_mins: number; status: string }[];
}

interface AlertItem {
  id: string;
  patient_id: string;
  title: string;
  message: string;
  type: string;
  created_at: string;
}

export default function OpdWorkspace({
  embedded = false,
  forcedRole,
}: {
  embedded?: boolean;
  forcedRole?: 'ADMIN' | 'DOCTOR' | 'PATIENT' | 'RECEPTIONIST';
}) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [fromPortal, setFromPortal] = useState<string | null>(null);
  const [doctors, setDoctors] = useState<DoctorState[]>([]);
  const [tokens, setTokens] = useState<TokenItem[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [modelCard, setModelCard] = useState<{ version: string; model: string; synthetic_data: boolean; mae_min: number; mae_waited_over_5min: number; within_5min_pct: number; baseline_mae_waited_over_5min: number } | null>(null);
  const [etlStats, setEtlStats] = useState<EtlStats | null>(null);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [deptFilter, setDeptFilter] = useState<string>('ALL');
  const [msg, setMsg] = useState<string | null>(null);
  const [busyEtl, setBusyEtl] = useState(false);

  const [proposals, setProposals] = useState<Proposal[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [patientQuery, setPatientQuery] = useState('');
  const [matches, setMatches] = useState<RegistryPatient[]>([]);
  const [patient, setPatient] = useState<RegistryPatient | null>(null);
  const [doctorId, setDoctorId] = useState('doc001');
  const [visitType, setVisitType] = useState('WALK_IN');
  const [slot, setSlot] = useState('');
  const [newP, setNewP] = useState<{ first_name: string; last_name: string; phone: string; date_of_birth: string } | null>(null);

  const loadQueue = async (activeUser?: AuthUser | null) => {
    const u = activeUser ?? user;
    if (u?.role === 'PATIENT') {
      const [ov, nt] = await Promise.all([
        api<{ tokens: TokenItem[] }>('/api/me/overview'),
        api<{ notifications: AlertItem[] }>('/api/opd/notifications').catch(() => ({ notifications: [] })),
      ]);
      setTokens(ov.tokens || []);
      setAlerts(nt.notifications || []);
      setDoctors([]);
      setProposals([]);
      return;
    }
    const res = await authFetch('/api/opd/queue');
    if (res.ok) {
      const d = await res.json();
      setDoctors(d.doctors || []);
      setTokens(d.tokens || []);
      setModelInfo(d.model_info || null);
      setModelCard(d.model_card || null);
      setEtlStats(d.etl_stats || null);
      setAlerts(d.recent_alerts || []);
      setProposals(d.proposals || []);
    }
  };
  usePolling(() => (user ? loadQueue() : undefined), 5000, user?.user_id);

  const guard = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      await loadQueue();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    const q = patientQuery.trim();
    if (!user || q.length < 2) return;
    const t = setTimeout(() => {
      api<{ patients: RegistryPatient[] }>(`/api/registry/patients?q=${encodeURIComponent(q)}`)
        .then((r) => setMatches(r.patients))
        .catch(() => setMatches([]));
    }, 250);
    return () => clearTimeout(t);
  }, [patientQuery, user]);

  useEffect(() => {
    const init = async () => {
      const from = typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('from') : null;
      if (from && ['patient', 'doctor', 'admin'].includes(from)) {
        setFromPortal(from);
      }
      const expectedRole =
        forcedRole ||
        (from === 'patient' ? 'PATIENT' : from === 'doctor' ? 'DOCTOR' : from === 'admin' ? 'ADMIN' : null);
      const defaultUserId =
        expectedRole === 'PATIENT' ? 'pat001'
        : expectedRole === 'DOCTOR' ? 'doc001'
        : expectedRole === 'ADMIN' ? 'admin001'
        : 'recep001';
      let current = getStoredUser();
      if (expectedRole) {
        if (!current || current.role !== expectedRole) {
          current = await loginDemoUser(defaultUserId, 'demo');
        }
      } else if (!current) {
        current = await loginDemoUser('recep001', 'demo');
      }
      setUser(current);
      await loadQueue(current);
    };
    init().catch((e) => setMsg(String(e)));
  }, [forcedRole]);

  const waitMargin = useMemo(() => {
    const err = modelCard?.mae_min || modelInfo?.val_rmse_mins || 4;
    return Math.max(2, Math.round(err));
  }, [modelCard, modelInfo]);

  const formatWaitWindow = (t: TokenItem) => {
    const eta = Math.max(0, Math.round(t.predicted_wait_mins || 0));
    const doc = doctors.find((d) => d.doctor_id === t.doctor_id);
    const docWaiting = tokens.filter((x) => x.doctor_id === t.doctor_id && x.status === 'WAITING');
    const idx = docWaiting.findIndex((x) => x.id === t.id);
    const ahead = idx >= 0 ? idx : 0;
    const parts: string[] = [];
    if (ahead > 0) parts.push(`${ahead} ahead`);
    if (doc?.avg_consult_mins) parts.push(`avg ${Math.round(doc.avg_consult_mins)}m/visit`);
    if (doc && doc.delay_mins > 0) parts.push(`+${doc.delay_mins}m delay`);
    const reason = parts.join(' · ') || 'Next in queue';
    if (eta <= 0) return { label: '0 min (Next)', reason };
    const low = Math.max(1, eta - waitMargin);
    const high = eta + waitMargin;
    return { label: `${low}–${high} min`, reason };
  };

  const visibleDoctors = useMemo(() => {
    if (user?.role === 'DOCTOR') return doctors.filter((d) => d.doctor_id === user.user_id);
    return doctors;
  }, [doctors, user]);

  const visibleTokens = useMemo(() => {
    if (user?.role === 'DOCTOR') return tokens.filter((t) => t.doctor_id === user.user_id);
    if (user?.role === 'PATIENT') return tokens.filter((t) => t.patient_id === user.user_id);
    return tokens;
  }, [tokens, user]);

  const waitingTokens = useMemo(() => visibleTokens.filter((t) => t.status === 'WAITING'), [visibleTokens]);

  const avgPredictedWait = useMemo(() => {
    if (waitingTokens.length === 0) return 0;
    const sum = waitingTokens.reduce((acc, t) => acc + (t.predicted_wait_mins || 0), 0);
    return Math.round(sum / waitingTokens.length);
  }, [waitingTokens]);

  const filteredTokens = useMemo(() => {
    if (deptFilter === 'ALL') return visibleTokens;
    return visibleTokens.filter((t) => t.department === deptFilter);
  }, [visibleTokens, deptFilter]);

  const handleIssueToken = (e: React.FormEvent) => {
    e.preventDefault();
    if (!patient) {
      setError('Pick a registered patient first (or register a new one).');
      return;
    }
    guard(async () => {
      const t = await post<TokenItem>('/api/opd/tokens', {
        patient_id: patient.id,
        doctor_id: doctorId,
        visit_type: visitType,
        scheduled_time: visitType === 'BOOKED' ? slot : undefined,
      });
      setMsg(`Issued ${t.token_number} to ${t.patient_name} · estimated wait ${t.predicted_wait_mins} min · WhatsApp alert sent.`);
      setPatient(null);
      setPatientQuery('');
    });
  };

  const handleRegister = () => guard(async () => {
    if (!newP) return;
    const p = await post<RegistryPatient>('/api/registry/patients', { ...newP, date_of_birth: newP.date_of_birth || undefined });
    setPatient(p);
    setNewP(null);
    setMsg(`Registered ${p.name} (${p.id}).`);
  });

  const handleSimulateEtl = async () => {
    setBusyEtl(true);
    await guard(async () => {
      const d = await post<{ ingested_rows: number }>('/api/opd/etl/simulate', { batch_size: 8 });
      setMsg(`Demo: ingested ${d.ingested_rows} synthetic HMS visits through the connector path; consult averages and ETAs refreshed.`);
    });
    setBusyEtl(false);
  };

  const handleTriggerDelay = (docId: string, delayMins: number) => guard(async () => {
    const d = await post<{ proposal: { tokens: unknown[]; to_doctor_name?: string } | null }>(`/api/opd/doctors/${docId}/delay`, { delay_mins: delayMins });
    setMsg(d.proposal
      ? `Delay recorded. Proposal: move ${d.proposal.tokens.length} walk-in(s) to ${d.proposal.to_doctor_name}. Approve above.`
      : `Delay for ${docId} set to ${delayMins} min. ETAs updated; no move would shorten anyone's wait.`);
  });

  const handleProposal = (id: string, approve: boolean) => guard(async () => {
    const d = await post<{ moved_count: number }>(`/api/opd/rebalance-proposals/${id}/${approve ? 'approve' : 'reject'}`);
    setMsg(approve ? `Moved ${d.moved_count} patient(s); they were notified on WhatsApp.` : 'Proposal rejected; queue unchanged.');
  });

  const handleStatus = (tokenId: string, status: string) => guard(async () => {
    await post(`/api/opd/tokens/${tokenId}/status`, { status });
    if (status === 'COMPLETED') setMsg('Visit completed — real wait and consult time recorded for learning.');
  });

  const handleCallAlert = (t: TokenItem) => guard(async () => {
    const res = await post<{ delivery_mode: string; phone: string; provider_error?: string }>(`/api/opd/tokens/${t.id}/call-alert`);
    if (res.delivery_mode === 'TWILIO_VOICE') {
      setMsg(`Voice call placed to ${res.phone} for ${t.patient_name} (${t.token_number}) with live wait time.`);
    } else {
      setMsg(`Alert logged (${res.delivery_mode})${res.provider_error ? `: ${res.provider_error}` : ''}`);
    }
  });

  const docName = (id: string) => doctors.find((d) => d.doctor_id === id)?.doctor_name || id;

  const dashboardHref =
    fromPortal === 'patient' ? '/patient'
    : fromPortal === 'doctor' ? '/doctor'
    : fromPortal === 'admin' ? '/admin'
    : user?.role === 'ADMIN' ? '/admin'
    : user?.role === 'DOCTOR' ? '/doctor'
    : user?.role === 'PATIENT' ? '/patient'
    : '/login';

  const rxHref = fromPortal ? `/pharmacist?from=${fromPortal}` : '/pharmacist';

  return (
    <div className={embedded ? 'space-y-6' : 'min-h-screen bg-zinc-50 px-6 py-8'}>
      <div className={embedded ? 'space-y-6' : 'mx-auto max-w-6xl space-y-6'}>
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            {!embedded && (
              <div className="flex items-center gap-3 text-sm">
                <Link href={dashboardHref} className="inline-flex items-center gap-1.5 font-medium text-zinc-700 hover:text-zinc-900">
                  <ArrowLeft className="h-4 w-4" /> Back to {fromPortal === 'patient' || user?.role === 'PATIENT' ? 'My Care' : fromPortal === 'doctor' || user?.role === 'DOCTOR' ? 'Doctor Dashboard' : fromPortal === 'admin' || user?.role === 'ADMIN' ? 'Admin Dashboard' : 'Sign In'}
                </Link>
                <span className="text-zinc-300">|</span>
                <Link href={rxHref} className="text-xs font-medium text-emerald-700 hover:underline">
                  {user?.role === 'PATIENT' ? 'Upload Prescription' : 'Prescription Safety'}
                </Link>
              </div>
            )}
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              {user?.role === 'PATIENT'
                ? 'My OPD Wait Time & Token'
                : user?.role === 'DOCTOR'
                ? 'My Upcoming OPD Patients'
                : 'Smart OPD Queue & Wait-Time Board'}
            </h1>
            <p className="text-xs text-zinc-500">
              Signed in as {user?.name} ({user?.role})
              {user?.role === 'PATIENT'
                ? ' · Your personal token status and estimated wait time'
                : user?.role === 'DOCTOR'
                ? ' · Patients assigned to you today'
                : " · Today's hospital queue · Booked patients served by slot, walk-ins by arrival"}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {user?.role === 'ADMIN' && <button
              onClick={handleSimulateEtl}
              disabled={busyEtl}
              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-60"
            >
              <Database className="h-3.5 w-3.5" /> {busyEtl ? 'Syncing...' : 'Sync Clinic Visits'}
            </button>}
            <button
              onClick={loadQueue}
              className="inline-flex items-center gap-1.5 rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          </div>
        </div>

        {error && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-800">{error}</div>}
        {proposals.map((p) => (
          <div key={p.id} className="rounded-2xl border border-amber-200 bg-amber-50 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2 text-sm text-amber-900">
                <Shuffle className="mt-0.5 h-4 w-4" />
                <div>
                  <b>{p.from_doctor_name || p.from_doctor_id}</b> is {p.delay_mins} min late. Move {p.tokens.length} walk-in(s) to <b>{p.to_doctor_name || p.to_doctor_id}</b>?
                  <div className="text-xs">{p.tokens.map((t) => `${t.token_number} ${t.patient_name} (now ~${t.current_wait_mins}m)`).join(' · ')}</div>
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={() => handleProposal(p.id, true)} className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-700">Approve &amp; notify</button>
                <button onClick={() => handleProposal(p.id, false)} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium hover:bg-zinc-100">Keep queue</button>
              </div>
            </div>
          </div>
        ))}
        {msg && <div className="rounded-xl border border-violet-200 bg-violet-50 px-4 py-2.5 text-sm text-violet-900">{msg}</div>}

        {/* PATIENT-ONLY VIEW: Show only their own token & wait time */}
        {user?.role === 'PATIENT' ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 font-semibold text-zinc-900">
                <Clock className="h-4 w-4 text-violet-600" /> My Token &amp; Estimated Wait Time
              </div>
              {visibleTokens.length === 0 ? (
                <p className="text-sm text-zinc-500">You do not have an active OPD token right now.</p>
              ) : (
                <div className="space-y-3">
                  {visibleTokens.map((t) => {
                    const win = formatWaitWindow(t);
                    return (
                      <div key={t.id} className="rounded-xl border border-violet-200 bg-violet-50/70 p-4 space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="text-lg font-bold text-violet-900">{t.token_number}</span>
                          <span className="rounded-full bg-white px-2.5 py-0.5 text-xs font-semibold text-violet-800">{t.status}</span>
                        </div>
                        <div className="text-sm text-zinc-800">{t.department} · {t.visit_type}</div>
                        <div className="text-sm font-semibold text-violet-700">
                          {t.status === 'WAITING' ? `Estimated wait: ${win.label}` : `Status: ${t.status}`}
                        </div>
                        {t.status === 'WAITING' && (
                          <div className="space-y-1 pt-1">
                            <div className="text-xs text-zinc-600">{win.reason}</div>
                            {t.wait_factors && t.wait_factors.length > 0 && (
                              <div className="rounded-lg border border-violet-200/80 bg-white/80 px-2.5 py-1.5 text-[11px] text-zinc-700">
                                <span className="font-semibold text-violet-900">Why this wait: </span>
                                {t.wait_factors
                                  .filter((f) => f.impact_mins > 0)
                                  .slice(0, 3)
                                  .map((f) =>
                                    f.key === 'doctor_delay'
                                      ? `Doctor is running ${Math.round(f.impact_mins)} min late`
                                      : f.key === 'queue_load'
                                      ? `${t.people_ahead ?? 1} patient(s) ahead (+${Math.round(f.impact_mins)}m)`
                                      : f.key === 'doctor_busy'
                                      ? `Doctor currently in consultation (+${Math.round(f.impact_mins)}m)`
                                      : f.key === 'avg_consult'
                                      ? `Longer consultations today (+${Math.round(f.impact_mins)}m)`
                                      : `Busy clinic hour (+${Math.round(f.impact_mins)}m)`
                                  )
                                  .join(' · ') || 'Normal consultation flow'}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
            <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 font-semibold text-zinc-900">
                <Bell className="h-4 w-4 text-emerald-600" /> My SMS / WhatsApp Alerts
              </div>
              {alerts.length === 0 ? (
                <p className="text-xs text-zinc-500">No alerts yet.</p>
              ) : (
                <div className="space-y-2">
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
        ) : (
        <>
        {/* KPI Strip */}
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Users className="h-3.5 w-3.5 text-violet-600" /> Waiting in Queue</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">{waitingTokens.length}</div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Clock className="h-3.5 w-3.5 text-violet-600" /> Avg Predicted Wait</div>
            <div className="mt-1 text-2xl font-semibold text-violet-700">
              {avgPredictedWait > 0 ? `${Math.max(1, avgPredictedWait - waitMargin)}–${avgPredictedWait + waitMargin} min` : '0 min'}
            </div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Activity className="h-3.5 w-3.5 text-emerald-600" /> Visits Completed</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">{etlStats?.total_visits ?? 0}</div>
            <div className="text-[11px] text-zinc-500">Avg consult: {etlStats?.avg_actual_consult ?? 0}m</div>
          </div>
          <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex items-center gap-2 text-xs text-zinc-500"><Cpu className="h-3.5 w-3.5 text-amber-600" /> Wait-Time Estimator</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-900">Live</div>
            <div className="text-[11px] text-zinc-500">
              {modelCard ? `${modelCard.within_5min_pct}% within ±5 min` : `Accuracy within ±${modelInfo?.val_rmse_mins ?? 3.8} min`}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Issue Token (Receptionist / Admin only) */}
          {(user?.role === 'ADMIN' || user?.role === 'RECEPTIONIST') && (
          <form data-tour="opd-checkin" onSubmit={handleIssueToken} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <Users className="h-4 w-4 text-violet-600" /> Check-In Patient
            </div>
            {patient ? (
              <div className="flex items-center justify-between rounded-lg border border-violet-200 bg-violet-50 px-3 py-2 text-sm">
                <span><b>{patient.name}</b> · {patient.id} · {patient.phone || 'no phone'}</span>
                <button type="button" onClick={() => setPatient(null)} className="text-xs text-violet-700 underline">change</button>
              </div>
            ) : (
              <div className="relative">
                <input
                  value={patientQuery}
                  onChange={(e) => setPatientQuery(e.target.value)}
                  placeholder="Search registered patient (name, ID, phone)"
                  className="w-full rounded-lg border px-3 py-2 text-sm"
                />
                {patientQuery.trim().length >= 2 && matches.length > 0 && (
                  <ul className="absolute z-10 mt-1 w-full rounded-lg border bg-white shadow">
                    {matches.map((m) => (
                      <li key={m.id}>
                        <button type="button" onClick={() => { setPatient(m); setMatches([]); }} className="w-full px-3 py-2 text-left text-sm hover:bg-zinc-50">
                          {m.name} <span className="text-xs text-zinc-500">· {m.id} · {m.phone}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            {!patient && !newP && (
              <button type="button" onClick={() => setNewP({ first_name: '', last_name: '', phone: '', date_of_birth: '' })} className="inline-flex items-center gap-1 text-xs text-violet-700">
                <UserPlus className="h-3.5 w-3.5" /> New patient
              </button>
            )}
            {newP && (
              <div className="space-y-2 rounded-lg border border-dashed p-3">
                <div className="grid grid-cols-2 gap-2">
                  <input className="rounded-lg border px-2 py-1.5 text-sm" placeholder="First name" value={newP.first_name} onChange={(e) => setNewP({ ...newP, first_name: e.target.value })} />
                  <input className="rounded-lg border px-2 py-1.5 text-sm" placeholder="Last name" value={newP.last_name} onChange={(e) => setNewP({ ...newP, last_name: e.target.value })} />
                  <input className="rounded-lg border px-2 py-1.5 text-sm" placeholder="Phone (WhatsApp)" value={newP.phone} onChange={(e) => setNewP({ ...newP, phone: e.target.value })} />
                  <input className="rounded-lg border px-2 py-1.5 text-sm" type="date" aria-label="Date of birth" value={newP.date_of_birth} onChange={(e) => setNewP({ ...newP, date_of_birth: e.target.value })} />
                </div>
                <div className="flex gap-2">
                  <button type="button" disabled={!newP.first_name} onClick={handleRegister} className="rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50">Register</button>
                  <button type="button" onClick={() => setNewP(null)} className="rounded-lg border px-3 py-1.5 text-xs">Cancel</button>
                </div>
              </div>
            )}
            <div className="grid grid-cols-2 gap-2">
              <select value={doctorId} onChange={(e) => setDoctorId(e.target.value)} className="rounded-lg border px-2 py-2 text-sm">
                {doctors.filter((d) => d.available).map((d) => (
                  <option key={d.doctor_id} value={d.doctor_id}>
                    {d.doctor_name || d.doctor_id} ({d.department})
                  </option>
                ))}
              </select>
              <select value={visitType} onChange={(e) => setVisitType(e.target.value)} className="rounded-lg border px-2 py-2 text-sm">
                <option value="WALK_IN">Walk-in</option>
                <option value="BOOKED">Booked slot</option>
              </select>
            </div>
            {visitType === 'BOOKED' && (
              <input type="time" value={slot} onChange={(e) => setSlot(e.target.value)} required aria-label="Appointment time"
                className="w-full rounded-lg border px-3 py-2 text-sm" />
            )}
            <button type="submit" className="w-full rounded-lg bg-violet-600 px-4 py-2 text-sm font-medium text-white hover:bg-violet-700">
              Issue Token &amp; Send SMS Alert
            </button>
          </form>
          )}

          {/* Doctor Delay & Auto-Rebalance */}
          <div data-tour="opd-delay" className={`${user?.role === 'DOCTOR' ? 'lg:col-span-3' : 'lg:col-span-2'} rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm`}>
            <div className="mb-3 flex items-center gap-2 font-semibold text-zinc-900">
              <Clock className="h-4 w-4 text-violet-600" /> {user?.role === 'DOCTOR' ? 'My OPD Pace & Delay Status' : 'Doctor Workload & Late-Doctor Rebalancing (staff-approved)'}
            </div>
            {user?.role === 'DOCTOR' && visibleDoctors[0] && (
              <div className={`mb-3 rounded-xl border p-3 text-xs ${visibleDoctors[0].delay_mins > 0 ? 'border-amber-200 bg-amber-50 text-amber-900' : 'border-emerald-200 bg-emerald-50 text-emerald-900'}`}>
                {visibleDoctors[0].delay_mins > 0 ? (
                  <span>
                    <strong>Delay Alert:</strong> You are currently running <strong>+{visibleDoctors[0].delay_mins} min</strong> late, affecting{' '}
                    <strong>{waitingTokens.length}</strong> waiting patient(s) (avg consult pace: <strong>{visibleDoctors[0].avg_consult_mins} min</strong>).
                  </span>
                ) : (
                  <span>
                    <strong>On Schedule:</strong> Your average consultation pace is <strong>{visibleDoctors[0].avg_consult_mins} min/visit</strong> across{' '}
                    <strong>{waitingTokens.length}</strong> waiting patient(s).
                  </span>
                )}
              </div>
            )}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {visibleDoctors.map((d) => {
                const qLen = tokens.filter((t) => t.doctor_id === d.doctor_id && t.status === 'WAITING').length;
                return (
                  <div key={d.doctor_id} className="flex items-center justify-between rounded-xl border bg-zinc-50 p-3 text-xs">
                    <div>
                      <div className="font-semibold text-zinc-900">{d.doctor_name || d.doctor_id} · {d.department}</div>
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
                        {docName(t.doctor_id)}
                        {t.reassigned_from_doctor_id && (
                          <span className="ml-1 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">
                            from {docName(t.reassigned_from_doctor_id)}
                          </span>
                        )}
                      </td>
                      <td className="py-2">
                        {t.status === 'WAITING' ? (() => {
                          const win = formatWaitWindow(t);
                          return (
                            <div className="space-y-1">
                              <div className="font-semibold text-violet-700">{win.label}</div>
                              <div className="text-[10px] text-zinc-500">{win.reason}</div>
                              {t.wait_factors && t.wait_factors.length > 0 && (
                                <div className="flex flex-wrap gap-1">
                                  {t.wait_factors.slice(0, 3).map((f, idx) => (
                                    <span
                                      key={idx}
                                      className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                        f.key === 'doctor_delay'
                                          ? 'bg-rose-100 text-rose-800'
                                          : f.impact_mins > 0
                                          ? 'bg-violet-100 text-violet-800'
                                          : 'bg-emerald-100 text-emerald-800'
                                      }`}
                                    >
                                      {f.factor}: {f.impact_mins > 0 ? `+${f.impact_mins}m` : `${f.impact_mins}m`}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          );
                        })() : <span className="text-zinc-400">—</span>}
                      </td>
                      <td className="py-2 font-medium">{t.status}</td>
                      <td className="py-2 space-x-1 whitespace-nowrap">
                        {t.status === 'WAITING' && (
                          <>
                            <button onClick={() => handleStatus(t.id, 'CALLED')} className="rounded bg-violet-600 px-2 py-1 text-white">
                              Call
                            </button>
                            <button onClick={() => handleCallAlert(t)} className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2 py-1 text-white hover:bg-emerald-700" title="Trigger Twilio Voice Call with patient's live wait time">
                              <PhoneCall className="h-3 w-3" /> Voice Call
                            </button>
                            <button onClick={() => handleStatus(t.id, 'NO_SHOW')} className="rounded border px-2 py-1 text-zinc-600">
                              No-Show
                            </button>
                          </>
                        )}
                        {t.status === 'CALLED' && (
                          <>
                            <button onClick={() => handleStatus(t.id, 'IN_CONSULTATION')} className="rounded bg-sky-600 px-2 py-1 text-white">
                              Start
                            </button>
                            <button onClick={() => handleCallAlert(t)} className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2 py-1 text-white hover:bg-emerald-700" title="Trigger Twilio Voice Call">
                              <PhoneCall className="h-3 w-3" /> Voice Call
                            </button>
                            <button onClick={() => handleStatus(t.id, 'NO_SHOW')} className="rounded border px-2 py-1 text-zinc-600">
                              No-Show
                            </button>
                          </>
                        )}
                        {t.status === 'IN_CONSULTATION' && (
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
        </>
        )}
      </div>
    </div>
  );
}
