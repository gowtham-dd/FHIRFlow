'use client';

import React, { useCallback, useEffect, useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import {
  Bell, CalendarDays, CheckCircle2, Clock, Globe, HeartPulse, Home, IndianRupee, Phone, PhoneIncoming,
  Pill, ShieldCheck, Sparkles, Stethoscope, Ticket, Wallet,
} from 'lucide-react';
import AppShell, { NavItem } from '@/components/AppShell';
import AgenticStudio from '@/components/AgenticStudio';
import LiveVoiceCall from '@/components/LiveVoiceCall';
import OpdWorkspace from '@/components/OpdWorkspace';
import PatientCalendarWidget from '@/components/PatientCalendarWidget';
import PatientInsuranceWidget from '@/components/PatientInsuranceWidget';
import PatientVisitHub from '@/components/fhirflow/PatientVisitHub';
import SafeRxWorkspace from '@/components/SafeRxWorkspace';
import { getStoredUser } from '@/lib/auth';
import { Button, Card, CardHeader, EmptyState, PageHeader, StatusBadge, inputClass } from '@/components/ui';
import {
  PatientNotification, PatientProfile, PendingVoiceCall,
  fetchPatientNotifications, fetchPatientProfile, fetchPendingVoiceCalls, updateCashThreshold,
} from '@/lib/api';
import { PATIENT_TRANSLATIONS, PatientLang } from '@/lib/i18n/patient_translations';

type Section = 'today' | 'opd_queue' | 'rx' | 'studio' | 'home' | 'visits' | 'coverage';
const DEFAULT_PATIENT_ID = 'pat001';

const DEFAULT_PROFILE: PatientProfile = {
  id: DEFAULT_PATIENT_ID,
  first_name: 'Robert',
  last_name: 'Johnson',
  date_of_birth: '1958-11-30',
  gender: 'M',
  phone: '',
  email: '',
  cash_threshold: 100000,
  active_policy: 'Star Health Comprehensive',
  policy_limit: 500000,
  deductible_used: 15000,
  primary_diagnosis: '',
};

export default function PatientPage() {
  const [section, setSection] = useState<Section>('today');

  useEffect(() => {
    const syncSection = (explicit?: string | null) => {
      const s = explicit || new URLSearchParams(window.location.search).get('section');
      if (s && ['today', 'opd_queue', 'rx', 'studio', 'home', 'visits', 'coverage'].includes(s)) {
        setSection(s as Section);
      }
    };
    syncSection();
    const onTourSection = (e: Event) => syncSection((e as CustomEvent<string>).detail);
    window.addEventListener('fhirflow-tour-section', onTourSection);
    return () => window.removeEventListener('fhirflow-tour-section', onTourSection);
  }, []);
  const [PATIENT_ID] = useState(() => getStoredUser()?.user_id || DEFAULT_PATIENT_ID);
  const [lang, setLang] = useState<PatientLang>('en');
  const [profile, setProfile] = useState<PatientProfile>(DEFAULT_PROFILE);
  const [notifications, setNotifications] = useState<PatientNotification[]>([]);
  const [calls, setCalls] = useState<PendingVoiceCall[]>([]);
  const [activeCall, setActiveCall] = useState<PendingVoiceCall | null>(null);
  const [threshold, setThreshold] = useState(100000);
  const [saved, setSaved] = useState(false);
  const t = PATIENT_TRANSLATIONS[lang] || PATIENT_TRANSLATIONS.en;

  const load = useCallback(async () => {
    const [p, n] = await Promise.all([
      fetchPatientProfile(PATIENT_ID).catch(() => null),
      fetchPatientNotifications(PATIENT_ID).catch(() => []),
    ]);
    if (p) {
      setProfile(p);
      setThreshold((cur) => (cur === 100000 ? p.cash_threshold || 100000 : cur));
    }
    setNotifications(n);
  }, [PATIENT_ID]);

  usePolling(load, 8000);

  // Ring the patient as soon as the claims voice agent places a call
  usePolling(async () => setCalls(await fetchPendingVoiceCalls(PATIENT_ID)), 3000);

  const saveThreshold = async () => {
    await updateCashThreshold(PATIENT_ID, threshold);
    setProfile((p) => ({ ...p, cash_threshold: threshold }));
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  const ringing = calls.find((c) => c.status === 'RINGING' || c.status === 'CONNECTED');
  const remaining = Math.max(0, (profile.policy_limit || 0) - (profile.deductible_used || 0));

  const nav: NavItem<Section>[] = [
    { id: 'today', label: "Today's visit", icon: Ticket, hint: 'Token, record access and prescriptions' },
    { id: 'studio', label: 'Ask my care assistant', icon: Sparkles, hint: 'Questions about your care, costs or symptoms' },
    { id: 'home', label: 'Home', icon: Home, badge: notifications.length, hint: 'Your care at a glance' },
    { id: 'visits', label: 'My visits', icon: CalendarDays, hint: t.visitCalendarTitle },
    { id: 'coverage', label: 'Insurance & costs', icon: ShieldCheck, hint: t.insuranceComparisonSub },
  ];

  const modules: NavItem<Section>[] = [
    { id: 'opd_queue', label: 'My OPD Wait Time', icon: Clock, hint: 'Live token status and estimated wait time' },
    { id: 'rx', label: 'Upload Prescription', icon: Pill, hint: 'Scan your prescription and check medicine safety' },
  ];

  const langPicker = (
    <label className="flex items-center gap-2 rounded-xl border border-zinc-200 bg-white px-3 py-1.5 text-sm text-zinc-600">
      <Globe className="h-4 w-4 text-zinc-400" />
      <select value={lang} onChange={(e) => setLang(e.target.value as PatientLang)} className="bg-transparent focus:outline-none" aria-label="Language">
        <option value="en">English</option>
        <option value="hi">हिंदी</option>
        <option value="ta">தமிழ்</option>
      </select>
    </label>
  );

  return (
    <AppShell role="PATIENT" nav={nav} modules={modules} active={section} onNavigate={setSection} topRight={langPicker}>
      {ringing && !activeCall && (
        <div className="mb-6 flex flex-col gap-4 rounded-2xl border border-ai-200 bg-ai-50 p-5 sm:flex-row sm:items-center animate-slide-up">
          <span className="relative flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-ai-600 text-white">
            <PhoneIncoming className="h-5 w-5" />
            <span className="absolute inset-0 animate-ping rounded-2xl bg-ai-400 opacity-30" />
          </span>
          <div className="flex-1">
            <div className="text-[15px] font-semibold text-ink">The claims assistant is calling you</div>
            <p className="text-sm text-zinc-600">
              About claim {ringing.claim_id}. It needs a small correction before your insurer can approve it — it only takes a minute.
            </p>
          </div>
          <Button variant="ai" size="lg" icon={Phone} onClick={() => setActiveCall(ringing)}>
            Answer call
          </Button>
        </div>
      )}

      {section === 'today' && <PatientVisitHub />}

      {section === 'opd_queue' && <OpdWorkspace embedded forcedRole="PATIENT" />}

      {section === 'rx' && <SafeRxWorkspace embedded forcedRole="PATIENT" />}

      {section === 'studio' && (
        <AgenticStudio
          role="PATIENT"
          heightClass={ringing && !activeCall ? 'h-[calc(100vh-16rem)]' : undefined}
          context={{ patient_id: PATIENT_ID, cash_threshold: profile.cash_threshold, lang }}
          onDataChanged={load}
          suggestions={[
            { label: "What's next in my care?", icon: CalendarDays, prompt: 'What are my upcoming visits and what do I need to do before them?' },
            { label: 'Will insurance cover it?', icon: ShieldCheck, prompt: 'How much of my bypass surgery will my insurance cover, and what might I pay myself?' },
            { label: 'I have a symptom', icon: Stethoscope, prompt: 'I have had a sore throat and mild fever since yesterday. Where should I go?' },
            { label: 'Change my cash limit', icon: Wallet, prompt: 'Set my cash payment limit to ₹50,000.' },
          ]}
        />
      )}

      {section === 'home' && (
        <div className="space-y-6">
          <PageHeader title={`Hello, ${profile.first_name}`} subtitle="Here is everything about your care in one place. Ask the assistant if anything is unclear." />

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Card>
              <div className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-50 text-brand-600"><ShieldCheck className="h-5 w-5" /></span>
                <div className="min-w-0">
                  <div className="text-[13px] text-zinc-500">My insurance</div>
                  <div className="truncate text-sm font-semibold text-ink">{profile.active_policy}</div>
                </div>
              </div>
              <div className="mt-4 text-[13px] text-zinc-500">Cover left this year</div>
              <div className="text-2xl font-semibold text-ink">₹{remaining.toLocaleString('en-IN')}</div>
            </Card>
            <Card>
              <div className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-50 text-amber-600"><Wallet className="h-5 w-5" /></span>
                <div>
                  <div className="text-[13px] text-zinc-500">I pay cash below</div>
                  <div className="text-2xl font-semibold text-ink">₹{(profile.cash_threshold || 0).toLocaleString('en-IN')}</div>
                </div>
              </div>
              <button onClick={() => setSection('coverage')} className="mt-4 text-[13px] font-medium text-brand-700 hover:underline">Change</button>
            </Card>
            <Card>
              <div className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-ai-50 text-ai-600"><Sparkles className="h-5 w-5" /></span>
                <div className="text-sm font-semibold text-ink">Have a question?</div>
              </div>
              <p className="mt-3 text-[13px] text-zinc-500">Ask about visits, costs or how you feel — in English, Hindi or Tamil.</p>
              <Button size="sm" variant="ai" className="mt-3" onClick={() => setSection('studio')}>Ask now</Button>
            </Card>
          </div>

          <Card>
            <CardHeader icon={Bell} title="Updates from the hospital" subtitle="Surgeries, scans and visit instructions." />
            {notifications.length === 0 ? (
              <EmptyState icon={HeartPulse} title={t.noVisits} />
            ) : (
              <ul className="space-y-3">
                {notifications.map((n) => (
                  <li key={n.id} className="rounded-xl border border-zinc-100 bg-zinc-50/60 p-4">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[15px] font-medium text-ink">{n.title}</span>
                      <StatusBadge status={n.type} />
                    </div>
                    <p className="mt-1 text-sm text-zinc-600">{n.message}</p>
                    {n.action_required && (
                      <p className="mt-2 flex items-start gap-2 text-sm font-medium text-brand-700">
                        <Clock className="mt-0.5 h-4 w-4 shrink-0" /> {n.action_required}
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      )}

      {section === 'visits' && (
        <div>
          <PageHeader title="My visits" subtitle="Your upcoming appointments, tests and surgery." />
          <PatientCalendarWidget lang={lang} />
        </div>
      )}

      {section === 'coverage' && (
        <div className="space-y-6">
          <PageHeader title="Insurance & costs" subtitle="What your policy covers and when it's better to pay cash." />
          <Card>
            <CardHeader icon={IndianRupee} title={t.cashThresholdLabel} subtitle={t.cashThresholdDesc} />
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
              <div className="relative sm:w-64">
                <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-sm text-zinc-400">₹</span>
                <input type="number" step={5000} min={0} className={`${inputClass} pl-8`} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
              </div>
              <Button onClick={saveThreshold} icon={saved ? CheckCircle2 : undefined} variant={saved ? 'success' : 'primary'}>
                {saved ? 'Saved' : t.saveThreshold}
              </Button>
            </div>
            <div className="mt-5 grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="rounded-xl bg-emerald-50/70 p-4 text-sm text-emerald-900">
                <div className="font-medium">Bills under ₹{threshold.toLocaleString('en-IN')}</div>
                <p className="mt-1 text-emerald-800/80">{t.cashRecommendation}</p>
              </div>
              <div className="rounded-xl bg-brand-50/70 p-4 text-sm text-brand-900">
                <div className="font-medium">Bills of ₹{threshold.toLocaleString('en-IN')} or more</div>
                <p className="mt-1 text-brand-800/80">{t.insuranceRecommendation}</p>
              </div>
            </div>
          </Card>
          <PatientInsuranceWidget
            lang={lang}
            activePolicy={profile.active_policy}
            policyLimit={profile.policy_limit}
            deductibleUsed={profile.deductible_used}
            cashThreshold={profile.cash_threshold}
          />
        </div>
      )}

      {activeCall && (
        <LiveVoiceCall
          call={activeCall}
          lang={lang}
          onClose={() => {
            setActiveCall(null);
            fetchPendingVoiceCalls(PATIENT_ID).then(setCalls);
            load();
          }}
        />
      )}
    </AppShell>
  );
}
