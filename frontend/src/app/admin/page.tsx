'use client';

import React, { useCallback, useEffect, useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import { Activity, BarChart2, Bed, Bell, Bot, CalendarClock, Clock, FileText, LayoutDashboard, Pill, Sparkles, Users, Workflow } from 'lucide-react';
import AppShell, { NavItem } from '@/components/AppShell';
import AgenticStudio from '@/components/AgenticStudio';
import AgentRunner from '@/components/AgentRunner';
import ActivityLog from '@/components/ActivityLog';
import AdminOverview from '@/components/admin/AdminOverview';
import ClaimsCenter from '@/components/admin/ClaimsCenter';
import AdminPatientManagementView from '@/components/AdminPatientManagementView';
import OpdWorkspace from '@/components/OpdWorkspace';
import SafeRxWorkspace from '@/components/SafeRxWorkspace';
import { PageHeader } from '@/components/ui';
import {
  Claim, DashboardStats, Doctor, EscalationTicket, HospitalCapacity, OtBookingRequest, PolicyUpdate,
  fetchClaims, fetchDoctors, fetchHospitalCapacity, fetchOtRequests, fetchPolicyUpdates, fetchStats, fetchTickets,
  runOperationClaimsAgent, runResourceOptimizerAgent,
} from '@/lib/api';

type Section = 'studio' | 'opd_queue' | 'medicines' | 'overview' | 'patients' | 'claims' | 'agents' | 'activity';

export default function AdminPage() {
  const [section, setSection] = useState<Section>('studio');

  useEffect(() => {
    const syncSection = (explicit?: string | null) => {
      const s = explicit || new URLSearchParams(window.location.search).get('section');
      if (s && ['studio', 'opd_queue', 'medicines', 'overview', 'patients', 'claims', 'agents', 'activity'].includes(s)) {
        setSection(s as Section);
      }
    };
    syncSection();
    const onTourSection = (e: Event) => syncSection((e as CustomEvent<string>).detail);
    window.addEventListener('fhirflow-tour-section', onTourSection);
    return () => window.removeEventListener('fhirflow-tour-section', onTourSection);
  }, []);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [claims, setClaims] = useState<Claim[]>([]);
  const [policies, setPolicies] = useState<PolicyUpdate[]>([]);
  const [tickets, setTickets] = useState<EscalationTicket[]>([]);
  const [capacity, setCapacity] = useState<HospitalCapacity | null>(null);
  const [otRequests, setOtRequests] = useState<OtBookingRequest[]>([]);
  const [doctors, setDoctors] = useState<Doctor[]>([]);

  const load = useCallback(async () => {
    const [s, c, p, t, cap, ot, d] = await Promise.all([
      fetchStats().catch(() => null),
      fetchClaims().catch(() => []),
      fetchPolicyUpdates().catch(() => []),
      fetchTickets().catch(() => []),
      fetchHospitalCapacity().catch(() => null),
      fetchOtRequests('PENDING').catch(() => []),
      fetchDoctors().catch(() => []),
    ]);
    const list = <T,>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : []);
    if (s) setStats(s);
    setClaims(list<Claim>(c));
    setPolicies(list<PolicyUpdate>(p));
    setTickets(list<EscalationTicket>(t));
    if (cap) setCapacity(cap);
    setOtRequests(list<OtBookingRequest>(ot));
    setDoctors(list<Doctor>(d));
  }, []);

  usePolling(load, 8000);

  const nav: NavItem<Section>[] = [
    { id: 'studio', label: 'Agentic Studio', icon: Sparkles, hint: 'Ask for anything — the studio uses every admin tool for you' },
    { id: 'overview', label: 'Overview', icon: LayoutDashboard, badge: otRequests.length, hint: 'Capacity, approvals and roster' },
    { id: 'patients', label: 'Patients', icon: Users, hint: 'Directory and AI-assisted intake' },
    { id: 'claims', label: 'Claims & policy', icon: FileText, hint: 'Multi-agent claim validation with voice follow-up' },
    { id: 'agents', label: 'Agents', icon: Bot, hint: 'Run individual operations agents' },
    { id: 'activity', label: 'Activity', icon: Activity, hint: 'Event stream and audit trail' },
  ];

  const modules: NavItem<Section>[] = [
    { id: 'opd_queue', label: 'OPD Queue & Wait-Time', icon: Clock, hint: 'Live tokens, wait predictions & doctor rebalancing' },
    { id: 'medicines', label: 'Medicine Catalogue', icon: Pill, hint: 'Add new medicines & review prescriptions' },
  ];

  return (
    <AppShell role="ADMIN" nav={nav} modules={modules} active={section} onNavigate={setSection}>
      {section === 'studio' && (
        <AgenticStudio
          role="ADMIN"
          onDataChanged={load}
          suggestions={[
            { label: 'Morning briefing', icon: LayoutDashboard, prompt: 'Give me a briefing: bed and OT capacity, pending OT requests, and any rejected claims or open tickets that need attention.' },
            { label: 'Clear OT approvals', icon: Bell, prompt: 'Show me the pending OT booking requests and approve the urgent ones.' },
            { label: 'Schedule an operation', icon: CalendarClock, prompt: 'Schedule a knee replacement for Mary Smith tomorrow at 10:30 AM in OT #2 with whichever orthopedic surgeon is available.' },
            { label: 'Why is a patient waiting?', icon: Workflow, prompt: 'Why is patient pat001 waiting? Trace the bottleneck and tell me how to fix it.' },
            { label: 'Optimise resources', icon: Bed, prompt: 'Run the resource optimizer and summarise the top two actions.' },
            { label: 'Claims health', icon: BarChart2, prompt: 'How are claims doing? Summarise approvals vs rejections, recent policy changes and open tickets.' },
          ]}
        />
      )}

      {section === 'opd_queue' && <OpdWorkspace embedded forcedRole="ADMIN" />}

      {section === 'medicines' && <SafeRxWorkspace embedded forcedRole="ADMIN" />}

      {section === 'overview' && (
        <AdminOverview stats={stats} capacity={capacity} otRequests={otRequests} doctors={doctors} claims={claims} onChanged={load} />
      )}

      {section === 'patients' && (
        <div>
          <PageHeader title="Patients" subtitle="Register patients by hand or paste an intake note and let the agent extract the record." />
          <AdminPatientManagementView />
        </div>
      )}

      {section === 'claims' && <ClaimsCenter claims={claims} policies={policies} tickets={tickets} onChanged={load} />}

      {section === 'agents' && (
        <div>
          <PageHeader title="Operations agents" subtitle="Each agent reads live hospital data, reasons with Gemini, then publishes its result to the event bus." />
          <AgentRunner
            agents={[
              {
                id: 'op-claims',
                name: 'Operation claims pre-approval',
                description: 'Reviews claims for surgical patients and flags missing pre-authorisation before the operation.',
                icon: FileText,
                run: () => runOperationClaimsAgent(),
              },
              {
                id: 'resources',
                name: 'OT & bed optimizer',
                description: 'Looks at bed occupancy, theatre utilisation and pending requests, and recommends how to rebalance.',
                icon: Bed,
                run: () => runResourceOptimizerAgent(),
              },
            ]}
          />
        </div>
      )}

      {section === 'activity' && <ActivityLog />}
    </AppShell>
  );
}
