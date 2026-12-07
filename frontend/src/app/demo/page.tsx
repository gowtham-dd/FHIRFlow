'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  AlertTriangle,
  ArrowLeft,
  Bell,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  MousePointer2,
  Pause,
  Pill,
  Play,
  RotateCcw,
  Terminal,
  UserRound,
} from 'lucide-react';
import { authFetch, loginDemoUser } from '@/lib/auth';

interface TourStep {
  id: string;
  targetId: string;
  roleBadge: string;
  title: string;
  what: string;
  why: string;
  apiLabel: string;
}

const TOUR_STEPS: TourStep[] = [
  {
    id: 'checkin',
    targetId: 'demo-btn-checkin',
    roleBadge: 'Step 1 · Patient / OPD Desk',
    title: 'Aarav Sharma (pat001) checks in as a Walk-In',
    what: 'We issue a live OPD token for Cardiology (doc001) and predict waiting time from queue depth + doctor duration.',
    why: 'Instead of waiting blindly in a hall, Aarav gets an exact ETA and a WhatsApp/SMS alert immediately.',
    apiLabel: 'POST /api/opd/tokens',
  },
  {
    id: 'rebalance',
    targetId: 'demo-btn-delay',
    roleBadge: 'Step 2 · OPD Smart Rebalancer',
    title: 'Dr. Jenkins runs 25 mins late → Auto-Rebalance',
    what: 'Reporting a +25m delay triggers the deterministic rebalancer to move Aarav to peer Cardiologist doc005.',
    why: 'Balances doctor workload automatically and sends Aarav an updated WhatsApp alert.',
    apiLabel: 'POST /api/opd/doctors/doc001/delay',
  },
  {
    id: 'rx-upload',
    targetId: 'demo-btn-rx',
    roleBadge: 'Step 3 · SafeRx (Gemini 3.8 Flash + 90% Gate)',
    title: 'Doctor prescribes Dolo 650 (67% frequency confidence)',
    what: 'LangGraph runs ATS Guardrails → Gemini extraction → 90% per-field confidence check → flags unclear frequency.',
    why: 'High drug-name confidence (98%) never hides low frequency confidence (67%). Routes to Prescriber Confirmation.',
    apiLabel: 'POST /api/prescriptions/digitize',
  },
  {
    id: 'doc-confirm',
    targetId: 'demo-btn-doc-confirm',
    roleBadge: 'Step 4 · Doctor Confirmation (RBAC)',
    title: 'Doctor edits & confirms unclear frequency',
    what: 'Doctor switches to doc001, corrects "unclear" → "twice daily", and confirms instructions.',
    why: 'Strict RBAC ensures only a Doctor (never a patient or pharmacist) confirms unclear clinical intent.',
    apiLabel: 'POST /api/prescriptions/{id}/review (DOCTOR)',
  },
  {
    id: 'pharm-verify',
    targetId: 'demo-btn-pharm-verify',
    roleBadge: 'Step 5 · Pharmacist Sign-Off & FHIR Bundle',
    title: 'Pharmacist verifies safety & generates FHIR R4',
    what: 'Pharmacist (pharm001) checks the 137-drug KB + interactions and signs off, writing a FHIR MedicationRequest + AuditEvent.',
    why: 'SafeRx supports human verification with full provenance—never silently auto-approving dispensing.',
    apiLabel: 'POST /api/prescriptions/{id}/review (PHARMACIST)',
  },
  {
    id: 'codemode',
    targetId: 'demo-btn-codemode',
    roleBadge: 'Step 6 · Admin Code Mode',
    title: 'Admin queries live hospital state via Code Mode',
    what: 'Admin runs `get_opd_queue()` and `list_rx_queue()` in Code Mode to inspect everything executed in this visit.',
    why: 'Every REST CRUD endpoint is mapped into the Admin Chatbot so operators can control the entire OS in plain words or code.',
    apiLabel: 'POST /api/admin/code-mode',
  },
];

export default function GuidedDemoTourPage() {
  const stageRef = useRef<HTMLDivElement>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const [autoPlay, setAutoPlay] = useState(false);
  const [executing, setExecuting] = useState(false);
  const [clicking, setClicking] = useState(false);
  const [cursorPos, setCursorPos] = useState({ x: 180, y: 140 });

  // Live state updated by real API calls
  const [tokenInfo, setTokenInfo] = useState<{ token_number: string; doctor_id: string; predicted_wait_mins: number; reassigned_from_doctor_id?: string } | null>(null);
  const [alerts, setAlerts] = useState<string[]>([]);
  const [rxInfo, setRxInfo] = useState<{ id: string; status: string; frequency: string; min_confidence: number; flags: number } | null>(null);
  const [codeModeReply, setCodeModeReply] = useState<string | null>(null);
  const [logLines, setLogLines] = useState<string[]>(['Ready. Click "Play Tour" or "Next Step" to watch Aarav Sharma (pat001) complete a full visit.']);

  const currentStep = TOUR_STEPS[stepIdx];

  const moveCursorToTarget = (targetId: string) => {
    const stage = stageRef.current;
    const el = document.getElementById(targetId);
    if (!stage || !el) return;
    const sRect = stage.getBoundingClientRect();
    const eRect = el.getBoundingClientRect();
    setCursorPos({
      x: eRect.left - sRect.left + eRect.width * 0.5,
      y: eRect.top - sRect.top + eRect.height * 0.5,
    });
  };

  useEffect(() => {
    const timer = setTimeout(() => moveCursorToTarget(currentStep.targetId), 80);
    return () => clearTimeout(timer);
  }, [stepIdx, currentStep.targetId]);

  const appendLog = (line: string) => setLogLines((prev) => [line, ...prev].slice(0, 6));

  const runCurrentStep = async () => {
    if (executing) return;
    setExecuting(true);
    moveCursorToTarget(currentStep.targetId);
    setClicking(true);
    setTimeout(() => setClicking(false), 450);

    try {
      if (currentStep.id === 'checkin') {
        await loginDemoUser('recep001', 'demo');
        const res = await authFetch('/api/opd/tokens', {
          method: 'POST',
          body: JSON.stringify({
            patient_id: 'pat001',
            doctor_id: 'doc001',
            visit_type: 'WALK_IN',
          }),
        });
        if (res.ok) {
          const t = await res.json();
          setTokenInfo(t);
          setAlerts((prev) => [`WhatsApp: Token ${t.token_number} issued for doc001 (~${t.predicted_wait_mins}m wait).`, ...prev]);
          appendLog(`✓ Step 1: Issued ${t.token_number} for Aarav Sharma (ETA ${t.predicted_wait_mins}m)`);
        }
      } else if (currentStep.id === 'rebalance') {
        await loginDemoUser('recep001', 'demo');
        const res = await authFetch('/api/opd/doctors/doc001/delay', {
          method: 'POST',
          body: JSON.stringify({ delay_mins: 25 }),
        });
        if (res.ok) {
          const d = await res.json();
          const proposal = d.proposals?.[0];
          if (proposal?.id) {
            await authFetch(`/api/opd/rebalance-proposals/${proposal.id}/approve`, { method: 'POST' });
            setTokenInfo((prev) => prev ? { ...prev, doctor_id: proposal.to_doctor_id || 'doc005', reassigned_from_doctor_id: 'doc001', predicted_wait_mins: Math.max(4, prev.predicted_wait_mins - 12) } : prev);
            setAlerts((prev) => [`WhatsApp: doc001 delayed 25m → approved rebalance to ${proposal.to_doctor_id || 'doc005'}.`, ...prev]);
          }
          appendLog(`✓ Step 2: doc001 +25m delay → approved rebalance proposal(s): ${d.proposals?.length || 0}`);
        }
      } else if (currentStep.id === 'rx-upload') {
        await loginDemoUser('doc001', 'demo');
        const res = await authFetch('/api/prescriptions/digitize', {
          method: 'POST',
          body: JSON.stringify({
            patient_id: 'pat001',
            prescriber_id: 'doc001',
            weight_kg: 68,
            extra_allergies: ['Penicillin'],
            items: [
              {
                raw_text: 'Dolo 650 ?? daily x 3d',
                drug_name: 'Dolo',
                strength: '650 mg',
                formulation: 'Tablet',
                dose: '1 tablet',
                route: 'oral',
                frequency: 'unclear (67%)',
                frequency_per_day: 2,
                duration_days: 3,
                confidence: { drug_name: 0.98, strength: 0.95, dose: 0.94, route: 0.96, frequency: 0.67, duration: 0.93 },
              },
            ],
          }),
        });
        if (res.ok) {
          const r = await res.json();
          setRxInfo({ id: r.id, status: r.status, frequency: 'unclear (67%)', min_confidence: r.min_confidence, flags: r.safety_flags.length });
          appendLog(`✓ Step 3: SafeRx ${r.id} flagged -> ${r.status} (freq 67% < 90%)`);
        }
      } else if (currentStep.id === 'doc-confirm') {
        if (rxInfo) {
          await loginDemoUser('doc001', 'demo');
          const res = await authFetch(`/api/prescriptions/${rxInfo.id}/review`, {
            method: 'POST',
            body: JSON.stringify({ decision: 'CONFIRMED', notes: 'Doctor confirmed twice daily (BD)' }),
          });
          if (res.ok) {
            const d = await res.json();
            setRxInfo((prev) => prev ? { ...prev, status: d.status, frequency: 'twice daily (confirmed)' } : prev);
            appendLog(`✓ Step 4: Doctor confirmed ${rxInfo.id} -> ${d.status}`);
          }
        }
      } else if (currentStep.id === 'pharm-verify') {
        if (rxInfo) {
          await loginDemoUser('pharm001', 'demo');
          const res = await authFetch(`/api/prescriptions/${rxInfo.id}/review`, {
            method: 'POST',
            body: JSON.stringify({ decision: 'VERIFIED', notes: '137-drug KB verified, FHIR Bundle ready' }),
          });
          if (res.ok) {
            const d = await res.json();
            setRxInfo((prev) => prev ? { ...prev, status: d.status } : prev);
            appendLog(`✓ Step 5: Pharmacist verified ${rxInfo.id} -> ${d.status} (FHIR Bundle + AuditEvent)`);
          }
        }
      } else if (currentStep.id === 'codemode') {
        await loginDemoUser('admin001', 'demo');
        const res = await authFetch('/api/admin/code-mode', {
          method: 'POST',
          body: JSON.stringify({ command: 'Check OPD queue and SafeRx prescriptions' }),
        });
        if (res.ok) {
          const d = await res.json();
          setCodeModeReply(d.reply);
          appendLog(`✓ Step 6: Admin Code Mode executed (${d.mode}) -> ${d.reply}`);
        }
      }
    } catch {
      appendLog('⚠ Backend unreachable on port 5000. Start FastAPI (`uvicorn app:app --port 5000`) to run live steps.');
    } finally {
      setExecuting(false);
    }
  };

  useEffect(() => {
    if (!autoPlay) return;
    const t = setTimeout(async () => {
      await runCurrentStep();
      if (stepIdx < TOUR_STEPS.length - 1) {
        setStepIdx((s) => s + 1);
      } else {
        setAutoPlay(false);
      }
    }, 2400);
    return () => clearTimeout(t);
  }, [autoPlay, stepIdx]);

  const restartTour = () => {
    setAutoPlay(false);
    setStepIdx(0);
    setTokenInfo(null);
    setAlerts([]);
    setRxInfo(null);
    setCodeModeReply(null);
    setLogLines(['Tour reset. Click "Auto-Play Tour" or "Run Step" to begin.']);
  };

  return (
    <div className="min-h-screen bg-zinc-50 px-6 py-6">
      <div className="mx-auto max-w-6xl space-y-5">
        {/* Top Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <Link href="/login" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900">
              <ArrowLeft className="h-4 w-4" /> Back to Workspaces
            </Link>
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              Interactive 1-Patient Guided Demo · Aarav Sharma (pat001)
            </h1>
            <p className="text-xs text-zinc-500">
              Watch the virtual cursor walk through PSID-01 (OPD Queue), PSID-02 (SafeRx), and Admin Code Mode with live API calls.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => setAutoPlay((p) => !p)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-brand-700"
            >
              {autoPlay ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              {autoPlay ? 'Pause Tour' : 'Auto-Play Tour'}
            </button>
            <button
              onClick={runCurrentStep}
              disabled={executing}
              className="rounded-xl border bg-white px-3.5 py-2 text-xs font-semibold text-zinc-800 hover:bg-zinc-100 disabled:opacity-50"
            >
              {executing ? 'Running...' : 'Run This Step'}
            </button>
            <button
              onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
              disabled={stepIdx === 0}
              className="rounded-xl border bg-white p-2 text-zinc-600 hover:bg-zinc-100 disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              onClick={() => setStepIdx((s) => Math.min(TOUR_STEPS.length - 1, s + 1))}
              disabled={stepIdx === TOUR_STEPS.length - 1}
              className="rounded-xl border bg-white p-2 text-zinc-600 hover:bg-zinc-100 disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
            <button onClick={restartTour} className="rounded-xl border bg-white p-2 text-zinc-600 hover:bg-zinc-100" title="Restart">
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Claude-in-Chrome Style Coach Banner */}
        <div className="rounded-2xl border border-brand-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="rounded-full bg-brand-50 px-3 py-1 text-xs font-semibold text-brand-700">
              {currentStep.roleBadge}
            </span>
            <code className="rounded bg-zinc-100 px-2.5 py-1 text-[11px] font-mono text-zinc-700">
              {currentStep.apiLabel}
            </code>
          </div>
          <h2 className="mt-2 text-lg font-semibold text-zinc-900">{currentStep.title}</h2>
          <div className="mt-2 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
            <div className="rounded-xl bg-zinc-50 p-3">
              <strong className="text-zinc-900">What is happening:</strong>{' '}
              <span className="text-zinc-600">{currentStep.what}</span>
            </div>
            <div className="rounded-xl bg-emerald-50/60 p-3">
              <strong className="text-emerald-900">Why it matters:</strong>{' '}
              <span className="text-emerald-800">{currentStep.why}</span>
            </div>
          </div>
          <div className="mt-3 flex gap-1.5">
            {TOUR_STEPS.map((st, idx) => (
              <button
                key={st.id}
                onClick={() => setStepIdx(idx)}
                className={`h-2 flex-1 rounded-full transition ${
                  idx === stepIdx ? 'bg-brand-600' : idx < stepIdx ? 'bg-emerald-500' : 'bg-zinc-200'
                }`}
                title={st.title}
              />
            ))}
          </div>
        </div>

        {/* Interactive Stage with Virtual Animated Cursor */}
        <div ref={stageRef} className="relative grid grid-cols-1 gap-5 lg:grid-cols-3">
          {/* Virtual Claude-style Cursor */}
          <div
            className="pointer-events-none absolute z-50 transition-all duration-700 ease-out"
            style={{ transform: `translate(${cursorPos.x}px, ${cursorPos.y}px)` }}
          >
            <div className={`relative -ml-2 -mt-2 flex items-center gap-1.5`}>
              {clicking && <span className="absolute -left-3 -top-3 h-10 w-10 animate-ping rounded-full bg-brand-400/60" />}
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-brand-600 text-white shadow-lg ring-4 ring-brand-200/70">
                <MousePointer2 className="h-4 w-4" />
              </span>
              <span className="rounded-full bg-zinc-900 px-2.5 py-0.5 text-[10px] font-semibold text-white shadow">
                Step {stepIdx + 1}
              </span>
            </div>
          </div>

          {/* Card 1: Patient Phone & OPD Queue (PSID-01) */}
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-zinc-900 text-sm">
                <UserRound className="h-4 w-4 text-violet-600" /> 1. Patient &amp; OPD (PSID-01)
              </div>
              <Clock className="h-4 w-4 text-zinc-400" />
            </div>

            <div className="rounded-xl bg-violet-50 p-3 text-xs space-y-1">
              <div className="text-zinc-500">Patient: Aarav Sharma (pat001)</div>
              {tokenInfo ? (
                <>
                  <div className="text-lg font-bold text-violet-900">{tokenInfo.token_number}</div>
                  <div className="text-violet-800">
                    Doctor: <strong>{tokenInfo.doctor_id}</strong> · ETA: <strong>{tokenInfo.predicted_wait_mins} mins</strong>
                  </div>
                  {tokenInfo.reassigned_from_doctor_id && (
                    <div className="inline-block rounded bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                      Auto-rebalanced from {tokenInfo.reassigned_from_doctor_id}
                    </div>
                  )}
                </>
              ) : (
                <div className="text-zinc-500">No token issued yet.</div>
              )}
            </div>

            <div className="flex flex-col gap-2">
              <button
                id="demo-btn-checkin"
                onClick={() => { setStepIdx(0); runCurrentStep(); }}
                className={`rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                  currentStep.id === 'checkin' ? 'bg-violet-600 ring-4 ring-violet-200' : 'bg-violet-600/90 hover:bg-violet-600'
                }`}
              >
                Check-In Walk-In (Aarav Sharma)
              </button>
              <button
                id="demo-btn-delay"
                onClick={() => { setStepIdx(1); runCurrentStep(); }}
                className={`rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                  currentStep.id === 'rebalance' ? 'bg-amber-600 ring-4 ring-amber-200' : 'bg-amber-600/90 hover:bg-amber-600'
                }`}
              >
                Simulate doc001 +25m Delay (Rebalance)
              </button>
            </div>

            {alerts.length > 0 && (
              <div className="space-y-1.5 border-t pt-3">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700">
                  <Bell className="h-3.5 w-3.5" /> Live WhatsApp / SMS Alerts
                </div>
                {alerts.slice(0, 2).map((a, i) => (
                  <div key={i} className="rounded-lg bg-emerald-50 p-2 text-[11px] text-emerald-900">{a}</div>
                ))}
              </div>
            )}
          </div>

          {/* Card 2: SafeRx Prescription & Safety (PSID-02) */}
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-zinc-900 text-sm">
                <Pill className="h-4 w-4 text-emerald-600" /> 2. SafeRx Pipeline (PSID-02)
              </div>
              <span className="text-[11px] text-zinc-500">90% Gate</span>
            </div>

            <div className="rounded-xl border bg-zinc-50 p-3 text-xs space-y-1.5">
              {rxInfo ? (
                <>
                  <div className="flex items-center justify-between">
                    <strong>{rxInfo.id} · Dolo 650 mg</strong>
                    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                      {rxInfo.status}
                    </span>
                  </div>
                  <div className="text-zinc-600">Frequency: {rxInfo.frequency}</div>
                  <div className="flex items-center gap-1.5 text-[11px] text-rose-700">
                    <AlertTriangle className="h-3.5 w-3.5" /> Min Field Confidence: {Math.round(rxInfo.min_confidence * 100)}%
                  </div>
                </>
              ) : (
                <div className="text-zinc-500">Waiting for prescription scan...</div>
              )}
            </div>

            <div className="flex flex-col gap-2">
              <button
                id="demo-btn-rx"
                onClick={() => { setStepIdx(2); runCurrentStep(); }}
                className={`rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                  currentStep.id === 'rx-upload' ? 'bg-zinc-900 ring-4 ring-zinc-300' : 'bg-zinc-900/90 hover:bg-zinc-900'
                }`}
              >
                Scan Rx (Dolo 650 · 67% Freq)
              </button>
              <button
                id="demo-btn-doc-confirm"
                onClick={() => { setStepIdx(3); runCurrentStep(); }}
                className={`rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                  currentStep.id === 'doc-confirm' ? 'bg-sky-600 ring-4 ring-sky-200' : 'bg-sky-600/90 hover:bg-sky-600'
                }`}
              >
                Doctor Confirm Unclear Frequency
              </button>
              <button
                id="demo-btn-pharm-verify"
                onClick={() => { setStepIdx(4); runCurrentStep(); }}
                className={`inline-flex items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                  currentStep.id === 'pharm-verify' ? 'bg-emerald-600 ring-4 ring-emerald-200' : 'bg-emerald-600/90 hover:bg-emerald-600'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" /> Pharmacist Verify &amp; FHIR
              </button>
            </div>
          </div>

          {/* Card 3: Admin Code Mode & Execution Log */}
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-zinc-900 text-sm">
                <Terminal className="h-4 w-4 text-zinc-900" /> 3. Admin Code Mode
              </div>
              <Link href="/admin" className="text-[11px] font-medium text-brand-600 hover:underline">
                Open Admin →
              </Link>
            </div>

            <button
              id="demo-btn-codemode"
              onClick={() => { setStepIdx(5); runCurrentStep(); }}
              className={`w-full rounded-xl px-3 py-2 text-xs font-semibold text-white transition ${
                currentStep.id === 'codemode' ? 'bg-brand-600 ring-4 ring-brand-200' : 'bg-zinc-900 hover:bg-zinc-800'
              }`}
            >
              Execute Code Mode Dashboard Check
            </button>

            {codeModeReply && (
              <div className="rounded-xl bg-zinc-900 p-3 font-mono text-[11px] text-emerald-300">
                {codeModeReply}
              </div>
            )}

            <div className="border-t pt-3 space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Live Tour Execution Log</div>
              {logLines.map((l, i) => (
                <div key={i} className="text-[11px] text-zinc-600">{l}</div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
