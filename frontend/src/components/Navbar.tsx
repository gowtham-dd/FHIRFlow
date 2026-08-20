'use client';

import React, { useEffect, useState } from 'react';
import { Activity, ShieldCheck, Cpu, RefreshCw, Radio } from 'lucide-react';
import { fetchLangSmithStatus, LangSmithStatus } from '@/lib/api';

interface NavbarProps {
  onRefresh: () => void;
  onOpenWorkflowModal: () => void;
  hasActiveWorkflow: boolean;
}

export default function Navbar({ onRefresh, onOpenWorkflowModal, hasActiveWorkflow }: NavbarProps) {
  const [langsmith, setLangsmith] = useState<LangSmithStatus | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);

  useEffect(() => {
    fetchLangSmithStatus()
      .then(setLangsmith)
      .catch(() => setLangsmith({ enabled: false, project: 'FHIRFlow', api_key_set: false }));
  }, []);

  const handleRefreshClick = () => {
    setIsRefreshing(true);
    onRefresh();
    setTimeout(() => setIsRefreshing(false), 800);
  };

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800 bg-slate-900/80 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 shadow-lg shadow-blue-500/20">
            <Cpu className="h-6 w-6 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl font-bold tracking-tight text-white">FHIRFlow</h1>
              <span className="rounded-full bg-blue-500/10 px-2.5 py-0.5 text-xs font-semibold text-blue-400 border border-blue-500/20">
                Next.js App
              </span>
            </div>
            <p className="text-xs text-slate-400">
              LangGraph Multi-Agent CPT Claim Validation
            </p>
          </div>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-3">
          {/* LangSmith Badge */}
          {langsmith && (
            <div className="hidden sm:flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-1.5 text-xs font-medium text-slate-300">
              <span className={`h-2 w-2 rounded-full ${langsmith.enabled ? 'bg-emerald-500 animate-pulse' : 'bg-slate-600'}`} />
              <ShieldCheck className="h-3.5 w-3.5 text-indigo-400" />
              <span>LangSmith: {langsmith.enabled ? langsmith.project : 'Disabled'}</span>
            </div>
          )}

          {/* Workflow Overlay Button */}
          {hasActiveWorkflow && (
            <button
              onClick={onOpenWorkflowModal}
              className="flex items-center gap-2 rounded-lg bg-indigo-600/90 px-3.5 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 animate-pulse-glow"
            >
              <Radio className="h-4 w-4 text-indigo-200" />
              <span>Live Workflow</span>
            </button>
          )}

          {/* Refresh Button */}
          <button
            onClick={handleRefreshClick}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700 hover:text-white"
            title="Refresh Data"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin text-blue-400' : ''}`} />
            <span className="hidden sm:inline">Refresh</span>
          </button>
        </div>
      </div>
    </header>
  );
}
