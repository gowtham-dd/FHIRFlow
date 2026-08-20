'use client';

import React from 'react';
import { ShieldCheck, AlertCircle } from 'lucide-react';
import { PolicyUpdate } from '@/lib/api';

interface PolicyUpdatesProps {
  policies: PolicyUpdate[];
}

export default function PolicyUpdates({ policies }: PolicyUpdatesProps) {
  const getImpactBadge = (impact: string) => {
    switch (impact.toLowerCase()) {
      case 'high':
        return <span className="text-[10px] font-bold text-rose-400 uppercase">High Impact</span>;
      case 'medium':
        return <span className="text-[10px] font-bold text-amber-400 uppercase">Medium Impact</span>;
      default:
        return <span className="text-[10px] font-bold text-emerald-400 uppercase">Low Impact</span>;
    }
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 backdrop-blur-md">
      <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-4 flex items-center gap-2">
        <ShieldCheck className="h-4 w-4 text-blue-400" /> Recent Policy Updates (Agent 2)
      </h3>

      {policies.length === 0 ? (
        <p className="text-xs text-slate-500 italic text-center py-4">No policy change events detected</p>
      ) : (
        <div className="space-y-3">
          {policies.map((p) => (
            <div
              key={p.id}
              className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-3 text-xs space-y-1 transition hover:border-slate-700"
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-200">{p.policy_code}</span>
                {getImpactBadge(p.impact || 'low')}
              </div>
              <p className="text-slate-400 text-[11px] leading-relaxed">
                {p.change_description}
              </p>
              <p className="text-[10px] text-slate-500 pt-1">
                Detected: {p.detected_at ? new Date(p.detected_at).toLocaleDateString() : 'Recent'}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
