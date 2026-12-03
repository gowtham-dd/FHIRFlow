'use client';

import React, { useState } from 'react';
import { usePolling } from '@/lib/usePolling';
import { Radio, ShieldCheck } from 'lucide-react';
import { AuditEvent, HospitalEvent, fetchAuditTrail, fetchHospitalEvents } from '@/lib/api';
import { Badge, Card, CardHeader, EmptyState, PageHeader, StatusBadge } from './ui';

function timeOf(ts: string) {
  const d = new Date(ts.includes('T') || ts.endsWith('Z') ? ts : ts.replace(' ', 'T') + 'Z');
  return isNaN(d.getTime()) ? ts : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function payloadSummary(p: Record<string, unknown>) {
  const keys = ['patient_name', 'procedure', 'scan_name', 'claim_id', 'decision', 'doctor_name', 'test_name', 'status'];
  const parts = keys.filter((k) => p?.[k]).map((k) => String(p[k]));
  return parts.length ? parts.join(' · ') : JSON.stringify(p).slice(0, 120);
}

export default function ActivityLog({ showAudit = true }: { showAudit?: boolean }) {
  const [events, setEvents] = useState<HospitalEvent[]>([]);
  const [audit, setAudit] = useState<AuditEvent[]>([]);

  usePolling(async () => {
    const [e, a] = await Promise.all([fetchHospitalEvents(30), showAudit ? fetchAuditTrail(30) : Promise.resolve([])]);
    setEvents(e);
    setAudit(a);
  }, 4000, showAudit);

  return (
    <div className="space-y-6">
      <PageHeader title="Activity" subtitle="Everything agents and people did, in order. Updates every few seconds." />
      <div className={showAudit ? 'grid grid-cols-1 gap-6 xl:grid-cols-2' : ''}>
        <Card>
          <CardHeader icon={Radio} title="Hospital event stream" subtitle="Events published between departments." />
          {events.length === 0 ? (
            <EmptyState title="No events yet" />
          ) : (
            <ol className="relative space-y-4 border-l border-zinc-200 pl-5">
              {events.map((e) => (
                <li key={e.id} className="relative">
                  <span className="absolute -left-[25px] top-1.5 h-2.5 w-2.5 rounded-full border-2 border-white bg-brand-500 ring-1 ring-brand-200" />
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-ink">{e.event_type.replace(/_/g, ' ').toLowerCase().replace(/^\w/, (c) => c.toUpperCase())}</span>
                    <span className="text-xs text-zinc-400">{timeOf(e.timestamp)}</span>
                  </div>
                  <p className="mt-0.5 text-[13px] text-zinc-500">{payloadSummary(e.payload)}</p>
                  <p className="text-xs text-zinc-400">by {e.source_agent}</p>
                </li>
              ))}
            </ol>
          )}
        </Card>

        {showAudit && (
          <Card>
            <CardHeader icon={ShieldCheck} title="Audit trail" subtitle="FHIR AuditEvent records for compliance." />
            {audit.length === 0 ? (
              <EmptyState title="No audit records yet" />
            ) : (
              <ul className="divide-y divide-zinc-100">
                {audit.map((a) => (
                  <li key={a.id} className="py-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-ink">{a.action.replace(/_/g, ' ').toLowerCase()}</span>
                      <Badge>{a.role}</Badge>
                      <StatusBadge status={a.status} />
                      <span className="ml-auto text-xs text-zinc-400">{timeOf(a.timestamp)}</span>
                    </div>
                    <p className="mt-0.5 text-[13px] text-zinc-500">
                      {a.agent_id} → {a.target_resource}
                      {a.reasoning && <span className="text-zinc-400"> · {a.reasoning}</span>}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        )}
      </div>
    </div>
  );
}
