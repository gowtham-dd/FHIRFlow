'use client';

import React, { useEffect, useState, useCallback } from 'react';
import Navbar from '@/components/Navbar';
import StatsCards from '@/components/StatsCards';
import UploadSection from '@/components/UploadSection';
import ClaimsTable from '@/components/ClaimsTable';
import PolicyUpdates from '@/components/PolicyUpdates';
import TicketsList from '@/components/TicketsList';
import WorkflowModal from '@/components/WorkflowModal';
import VoiceInterfaceModal from '@/components/VoiceInterfaceModal';
import {
  fetchStats,
  fetchClaims,
  fetchPolicyUpdates,
  fetchTickets,
  fetchWorkflows,
  fetchWorkflowMessages,
  DashboardStats,
  Claim,
  PolicyUpdate,
  EscalationTicket,
  WorkflowMessage,
} from '@/lib/api';

export default function Home() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [claims, setClaims] = useState<Claim[]>([]);
  const [policies, setPolicies] = useState<PolicyUpdate[]>([]);
  const [tickets, setTickets] = useState<EscalationTicket[]>([]);
  const [recentWorkflows, setRecentWorkflows] = useState<any[]>([]);

  const [isLoading, setIsLoading] = useState(true);
  const [activeWorkflowId, setActiveWorkflowId] = useState<string | null>(null);
  const [activeClaimId, setActiveClaimId] = useState<string | null>(null);

  const [isWorkflowModalOpen, setIsWorkflowModalOpen] = useState(false);
  const [isVoiceModalOpen, setIsVoiceModalOpen] = useState(false);

  const [workflowMessages, setWorkflowMessages] = useState<WorkflowMessage[]>([]);
  const [currentStep, setCurrentStep] = useState<string>('Initializing');
  const [workflowStatus, setWorkflowStatus] = useState<string>('pending');

  // Load all dashboard data
  const loadDashboardData = useCallback(async () => {
    try {
      setIsLoading(true);
      const [sData, cData, pData, tData, wData] = await Promise.all([
        fetchStats().catch(() => null),
        fetchClaims().catch(() => []),
        fetchPolicyUpdates().catch(() => []),
        fetchTickets().catch(() => []),
        fetchWorkflows().catch(() => []),
      ]);

      if (sData) setStats(sData);
      setClaims(cData);
      setPolicies(pData);
      setTickets(tData);
      setRecentWorkflows(wData);
    } catch (err) {
      console.error('Error loading dashboard data:', err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboardData();
  }, [loadDashboardData]);

  // Handle workflow creation trigger
  const handleWorkflowTriggered = async (batchId: string) => {
    // Poll recent workflows to find the newly created workflow ID
    setTimeout(async () => {
      try {
        const wfs = await fetchWorkflows();
        setRecentWorkflows(wfs);
        if (wfs.length > 0) {
          const latest = wfs[0];
          setActiveWorkflowId(latest.id);
          setActiveClaimId(latest.claim_id || latest.id);
          setIsWorkflowModalOpen(true);
        }
      } catch (e) {
        console.error(e);
      }
    }, 1000);
  };

  // Poll active workflow state
  useEffect(() => {
    if (!activeWorkflowId) return;

    const interval = setInterval(async () => {
      try {
        const res = await fetchWorkflowMessages(activeWorkflowId);
        setWorkflowMessages(res.messages || []);
        if (res.current_step) setCurrentStep(res.current_step);
        if (res.status) setWorkflowStatus(res.status);

        // Check if Agent 5B Voice step is active
        if (
          res.current_step?.toLowerCase().includes('agent 5b') ||
          res.current_step?.toLowerCase().includes('voice')
        ) {
          setIsVoiceModalOpen(true);
        }

        // When completed or errored
        if (res.status === 'completed' || res.status === 'error') {
          setTimeout(() => {
            loadDashboardData();
          }, 1500);
        }
      } catch (err) {
        console.error('Polling workflow error:', err);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [activeWorkflowId, loadDashboardData]);

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100 selection:bg-blue-500 selection:text-white">
      {/* Top Glass Navbar */}
      <Navbar
        onRefresh={loadDashboardData}
        onOpenWorkflowModal={() => setIsWorkflowModalOpen(true)}
        hasActiveWorkflow={!!activeWorkflowId}
      />

      {/* Main Content Area */}
      <main className="flex-1 mx-auto w-full max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
        {/* Stats Metrics Cards */}
        <StatsCards stats={stats} isLoading={isLoading} />

        {/* Core Layout Grid */}
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-3">
          {/* Left Column (Upload & Recent Workflows) */}
          <div className="lg:col-span-1 space-y-6">
            <UploadSection
              onWorkflowTriggered={handleWorkflowTriggered}
              recentWorkflows={recentWorkflows}
            />
            <PolicyUpdates policies={policies} />
          </div>

          {/* Right Column (Claims Table & Tickets) */}
          <div className="lg:col-span-2 space-y-6">
            <ClaimsTable claims={claims} isLoading={isLoading} />
            <TicketsList tickets={tickets} />
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800 bg-slate-900/50 py-6 text-center text-xs text-slate-500">
        <p>FHIRFlow Multi-Agent Healthcare Platform • Next.js Frontend • Groq GPT-OSS-120B & LangGraph Engine</p>
      </footer>

      {/* Interactive Workflow Overlay Modal */}
      <WorkflowModal
        isOpen={isWorkflowModalOpen}
        onClose={() => setIsWorkflowModalOpen(false)}
        claimId={activeClaimId}
        currentStep={currentStep}
        status={workflowStatus}
        messages={workflowMessages}
      />

      {/* Voice Call Interface Modal for Agent 5B */}
      <VoiceInterfaceModal
        isOpen={isVoiceModalOpen}
        onClose={() => setIsVoiceModalOpen(false)}
        workflowId={activeWorkflowId}
      />
    </div>
  );
}
