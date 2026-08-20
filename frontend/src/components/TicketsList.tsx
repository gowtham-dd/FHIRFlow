'use client';

import React from 'react';
import { AlertTriangle, UserCheck } from 'lucide-react';
import { EscalationTicket } from '@/lib/api';

interface TicketsListProps {
  tickets: EscalationTicket[];
}

export default function TicketsList({ tickets }: TicketsListProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 backdrop-blur-md">
      <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-4 flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 text-amber-400" /> Human Escalation Tickets (Agent 5A)
      </h3>

      {tickets.length === 0 ? (
        <p className="text-xs text-slate-500 italic text-center py-4">No open human-in-the-loop tickets</p>
      ) : (
        <div className="space-y-3">
          {tickets.map((t) => (
            <div
              key={t.id}
              className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-3 text-xs space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-amber-300 font-mono">{t.id}</span>
                <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-400 uppercase">
                  {t.priority || 'High'}
                </span>
              </div>
              <p className="text-slate-300 text-[11px] font-medium">{t.issue}</p>
              <div className="flex items-center justify-between text-[10px] text-slate-400 pt-1">
                <span>Claim: {t.claim_id}</span>
                <span>Patient: {t.patient_id}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
