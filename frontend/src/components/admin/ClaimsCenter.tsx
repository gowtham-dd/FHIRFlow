'use client';

import React, { useEffect, useRef, useState } from 'react';
import { FileJson, FlaskConical, GitBranch, Phone, ScrollText, Search, Ticket, Upload } from 'lucide-react';
import {
  Claim, EscalationTicket, PolicyUpdate, WorkflowMessage,
  fetchWorkflowMessages, fetchWorkflows, runTestClaimWorkflow, sendVoiceResponse, uploadClaimFile,
} from '@/lib/api';
import { usePolling } from '@/lib/usePolling';
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, StatusBadge, Tabs, cx, inputClass } from '../ui';

type Workflow = { id: string; claim_id: string; status: string; current_step: string; start_time: string };

function WorkflowLog({ workflowId }: { workflowId: string }) {
  const [messages, setMessages] = useState<WorkflowMessage[]>([]);
  const [status, setStatus] = useState('running');
  const endRef = useRef<HTMLDivElement>(null);

  usePolling(async () => {
    const data = await fetchWorkflowMessages(workflowId);
    setMessages(data.messages || []);
    setStatus(data.status || 'running');
  }, 1500, workflowId);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'nearest' });
  }, [messages]);

  const waitingOnPatient = messages.some((m) => /Ringing patient/.test(m.message)) && !messages.some((m) => m.agent === 'Patient' || /did not answer/.test(m.message));

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={status} />
        <span className="font-mono text-xs text-zinc-400">{workflowId}</span>
      </div>
      {waitingOnPatient && (
        <div className="flex flex-col gap-3 rounded-xl border border-ai-200 bg-ai-50 px-4 py-3 sm:flex-row sm:items-center">
          <Phone className="h-4 w-4 shrink-0 text-ai-600" />
          <p className="flex-1 text-[13px] text-ai-700">
            The voice agent is ringing the patient. They can join the live call from the Patient portal. You can also record their answer here.
          </p>
          <div className="flex gap-2">
            <Button size="sm" variant="secondary" onClick={() => sendVoiceResponse(workflowId, 'NO')}>Patient said no</Button>
            <Button size="sm" variant="ai" onClick={() => sendVoiceResponse(workflowId, 'YES')}>Patient said yes</Button>
          </div>
        </div>
      )}
      <ol className="max-h-80 space-y-1.5 overflow-y-auto rounded-xl border border-zinc-100 bg-zinc-50/70 p-3">
        {messages.length === 0 ? (
          <li className="py-4 text-center text-[13px] text-zinc-400">Waiting for the first agent update…</li>
        ) : (
          messages.map((m, i) => (
            <li key={i} className="flex gap-3 text-[13px]">
              <span className={cx('w-20 shrink-0 font-medium', m.agent === 'Patient' ? 'text-brand-700' : 'text-ai-700')}>{m.agent}</span>
              <span className="text-zinc-700">{m.message}</span>
            </li>
          ))
        )}
        <div ref={endRef} />
      </ol>
    </div>
  );
}

export default function ClaimsCenter({
  claims,
  policies,
  tickets,
  onChanged,
}: {
  claims: Claim[];
  policies: PolicyUpdate[];
  tickets: EscalationTicket[];
  onChanged: () => void;
}) {
  const [tab, setTab] = useState<'claims' | 'policies' | 'tickets'>('claims');
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  const [selectedWf, setSelectedWf] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [query, setQuery] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);

  const loadWorkflows = async () => {
    try {
      const wfs = await fetchWorkflows();
      setWorkflows(wfs);
      return wfs;
    } catch {
      return [];
    }
  };

  usePolling(() => {
    loadWorkflows();
    onChanged();
  }, 5000);

  const afterStart = async (msg: string, workflowId?: string) => {
    setNote(msg);
    if (workflowId) {
      setSelectedWf(workflowId);
      return;
    }
    setTimeout(async () => {
      const wfs = await loadWorkflows();
      if (wfs[0]) setSelectedWf(wfs[0].id);
    }, 1200);
  };

  const upload = async (file: File) => {
    if (!file.name.endsWith('.json')) {
      setNote('Please choose a .json claim file.');
      return;
    }
    setBusy(true);
    try {
      const res = await uploadClaimFile(file);
      await afterStart(res.message || 'Workflow started');
    } catch {
      setNote('Upload failed — is the API server running?');
    } finally {
      setBusy(false);
    }
  };

  const runSample = async () => {
    setBusy(true);
    try {
      const res = await runTestClaimWorkflow();
      await afterStart(`Running the claims pipeline on sample claim ${res.claim_id}`, res.workflow_id);
    } finally {
      setBusy(false);
    }
  };

  const filtered = claims.filter((c) =>
    [c.id, c.patient_id, c.patient_name, c.procedure_code, c.decision].join(' ').toLowerCase().includes(query.toLowerCase()),
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Claims & policy"
        subtitle="Validate insurance claims with the multi-agent pipeline. Rejections are followed up by a live voice call with the patient."
      />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        <Card className="xl:col-span-2">
          <CardHeader icon={Upload} title="Submit a claim" subtitle="Single claim or a batch array, in JSON." />
          <input ref={fileRef} type="file" accept=".json" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
          <button
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
            }}
            className={cx(
              'flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-8 text-center transition',
              drag ? 'border-brand-400 bg-brand-50' : 'border-zinc-200 hover:border-brand-300 hover:bg-zinc-50',
            )}
          >
            <FileJson className="h-8 w-8 text-zinc-400" />
            <span className="mt-2 text-sm font-medium text-zinc-700">Drop a claim file or click to browse</span>
            <span className="mt-0.5 text-xs text-zinc-500">The workflow starts as soon as it uploads</span>
          </button>
          <div className="mt-3 flex items-center gap-2">
            <Button variant="secondary" icon={FlaskConical} loading={busy} onClick={runSample} className="flex-1">
              Run sample claim
            </Button>
          </div>
          {note && <p className="mt-3 rounded-lg bg-zinc-50 px-3 py-2 text-[13px] text-zinc-600">{note}</p>}

          <div className="mt-5 border-t border-zinc-100 pt-4">
            <div className="mb-2 text-[13px] font-medium text-zinc-700">Recent runs</div>
            {workflows.length === 0 ? (
              <p className="text-[13px] text-zinc-400">No runs yet.</p>
            ) : (
              <ul className="max-h-56 space-y-1 overflow-y-auto">
                {workflows.slice(0, 10).map((w) => (
                  <li key={w.id}>
                    <button
                      onClick={() => setSelectedWf(w.id)}
                      className={cx(
                        'flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left text-[13px] transition',
                        selectedWf === w.id ? 'bg-brand-50 text-brand-700' : 'hover:bg-zinc-50',
                      )}
                    >
                      <span className="truncate font-medium">{w.claim_id || w.id}</span>
                      <StatusBadge status={w.status} />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>

        <Card className="xl:col-span-3">
          <CardHeader icon={GitBranch} title="Live pipeline" subtitle="Policy check → FHIR sync → validation → approval or voice follow-up." />
          {selectedWf ? (
            <WorkflowLog key={selectedWf} workflowId={selectedWf} />
          ) : (
            <EmptyState icon={GitBranch} title="Pick a run to follow it live" hint="Or submit a claim — its run opens here automatically." />
          )}
        </Card>
      </div>

      <Card>
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <Tabs
            value={tab}
            onChange={setTab}
            items={[
              { value: 'claims', label: `Claims (${claims.length})`, icon: ScrollText },
              { value: 'policies', label: `Policy changes (${policies.length})`, icon: FileJson },
              { value: 'tickets', label: `Tickets (${tickets.length})`, icon: Ticket },
            ]}
          />
          {tab === 'claims' && (
            <div className="relative sm:w-72">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-400" />
              <input className={cx(inputClass, 'pl-9')} placeholder="Search claims" value={query} onChange={(e) => setQuery(e.target.value)} />
            </div>
          )}
        </div>

        {tab === 'claims' &&
          (filtered.length === 0 ? (
            <EmptyState icon={ScrollText} title="No claims yet" />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-zinc-100 text-[13px] text-zinc-500">
                    <th className="py-2.5 pr-4 font-medium">Claim</th>
                    <th className="py-2.5 pr-4 font-medium">Patient</th>
                    <th className="py-2.5 pr-4 font-medium">Code</th>
                    <th className="py-2.5 pr-4 font-medium">Decision</th>
                    <th className="py-2.5 font-medium">Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100">
                  {filtered.map((c) => (
                    <tr key={c.id} className="align-top">
                      <td className="py-3 pr-4 font-mono text-[13px] text-zinc-600">{c.id}</td>
                      <td className="py-3 pr-4 text-ink">{c.patient_name || c.patient_id || '—'}</td>
                      <td className="py-3 pr-4 font-mono text-[13px] text-zinc-600">{c.procedure_code || '—'}</td>
                      <td className="py-3 pr-4"><StatusBadge status={c.decision || c.status} /></td>
                      <td className="max-w-md py-3 text-[13px] text-zinc-500"><span className="line-clamp-2">{c.reasoning || '—'}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}

        {tab === 'policies' &&
          (policies.length === 0 ? (
            <EmptyState title="No policy changes detected" />
          ) : (
            <ul className="divide-y divide-zinc-100">
              {policies.map((p) => (
                <li key={p.id} className="py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone="info">{p.policy_code}</Badge>
                    {p.effective_date && <span className="text-xs text-zinc-400">effective {p.effective_date}</span>}
                  </div>
                  <p className="mt-1 text-sm text-ink">{p.change_description}</p>
                  {p.impact && <p className="mt-0.5 text-[13px] text-zinc-500">{p.impact}</p>}
                </li>
              ))}
            </ul>
          ))}

        {tab === 'tickets' &&
          (tickets.length === 0 ? (
            <EmptyState title="No tickets" />
          ) : (
            <ul className="divide-y divide-zinc-100">
              {tickets.map((t) => (
                <li key={t.id} className="flex flex-col gap-1 py-3 sm:flex-row sm:items-center sm:gap-4">
                  <span className="w-28 shrink-0 font-mono text-[13px] text-zinc-500">{t.id}</span>
                  <span className="flex-1 text-sm text-ink">{t.issue}</span>
                  <span className="flex gap-2">
                    <StatusBadge status={t.priority} />
                    <StatusBadge status={t.status} />
                  </span>
                </li>
              ))}
            </ul>
          ))}
      </Card>
    </div>
  );
}
