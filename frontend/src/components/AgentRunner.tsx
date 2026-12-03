'use client';

import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Brain, CheckCircle2, CircleAlert, Eye, Play, Zap } from 'lucide-react';
import { Badge, Button, Card, EmptyState, StatusBadge, cx } from './ui';

export interface AgentInput {
  key: string;
  label: string;
  options?: Array<{ value: string; label: string }>;
  placeholder?: string;
}

export interface AgentOutput {
  agent_summary?: string;
  recommendation?: string;
  llm_analysis?: string;
  message?: string;
  status_label?: string;
  readiness_score?: number;
  occupancy_rate?: number;
  ot_utilization?: number;
  total_count?: number;
  asa_class?: string;
  scan_id?: string;
  checkpoints?: Array<{ name: string; status?: string; ready?: boolean }>;
  operation_claims?: Array<Record<string, string | undefined>>;
  reasoning_steps?: { sense?: string[]; plan?: string[]; act?: string[] };
}

export interface AgentDef {
  id: string;
  name: string;
  description: string;
  icon: React.ElementType;
  inputs?: AgentInput[];
  defaults?: Record<string, string>;
  run: (values: Record<string, string>) => Promise<unknown>;
}

function pickSummary(out?: AgentOutput): string | null {
  return out?.agent_summary || out?.recommendation || out?.llm_analysis || out?.message || out?.status_label || null;
}

export default function AgentRunner({ agents }: { agents: AgentDef[] }) {
  const [selected, setSelected] = useState(agents[0]?.id);
  const [values, setValues] = useState<Record<string, Record<string, string>>>(
    Object.fromEntries(agents.map((a) => [a.id, { ...(a.defaults || {}) }])),
  );
  const [running, setRunning] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, { out?: AgentOutput; error?: string; at: string }>>({});

  const agent = agents.find((a) => a.id === selected) || agents[0];
  const result = results[agent.id];

  const run = async () => {
    setRunning(agent.id);
    try {
      const out = await agent.run(values[agent.id] || {});
      setResults((r) => ({ ...r, [agent.id]: { out: out as AgentOutput, at: new Date().toLocaleTimeString() } }));
    } catch (e) {
      setResults((r) => ({ ...r, [agent.id]: { error: (e as Error).message || 'Agent failed', at: new Date().toLocaleTimeString() } }));
    } finally {
      setRunning(null);
    }
  };

  const out = result?.out;
  const summary = pickSummary(out);
  const steps = out?.reasoning_steps;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
      {/* Agent list */}
      <div className="space-y-2">
        {agents.map((a) => {
          const Icon = a.icon;
          const active = a.id === agent.id;
          const r = results[a.id];
          return (
            <button
              key={a.id}
              onClick={() => setSelected(a.id)}
              className={cx(
                'flex w-full items-start gap-3 rounded-2xl border p-4 text-left transition',
                active ? 'border-ai-300 bg-ai-50/60 shadow-card' : 'border-zinc-200 bg-white hover:border-zinc-300',
              )}
            >
              <span className={cx('flex h-9 w-9 shrink-0 items-center justify-center rounded-xl', active ? 'bg-ai-600 text-white' : 'bg-zinc-100 text-zinc-500')}>
                <Icon className="h-[18px] w-[18px]" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2">
                  <span className="text-sm font-medium text-ink">{a.name}</span>
                  {r && !r.error && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />}
                </span>
                <span className="mt-0.5 block text-[13px] text-zinc-500 line-clamp-2">{a.description}</span>
              </span>
            </button>
          );
        })}
      </div>

      {/* Detail */}
      <Card className="lg:col-span-2">
        <div className="flex flex-col gap-4 border-b border-zinc-100 pb-4 sm:flex-row sm:items-end">
          <div className="flex-1">
            <div className="flex items-center gap-2">
              <h3 className="text-base font-semibold text-ink">{agent.name}</h3>
              <Badge tone="ai">Gemini</Badge>
            </div>
            <p className="mt-1 text-[13px] text-zinc-500">{agent.description}</p>
            {agent.inputs && agent.inputs.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-3">
                {agent.inputs.map((inp) => (
                  <label key={inp.key} className="text-[13px]">
                    <span className="mb-1 block font-medium text-zinc-600">{inp.label}</span>
                    {inp.options ? (
                      <select
                        className="rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-sm focus:border-brand-400 focus:outline-none"
                        value={values[agent.id]?.[inp.key] || ''}
                        onChange={(e) => setValues((v) => ({ ...v, [agent.id]: { ...v[agent.id], [inp.key]: e.target.value } }))}
                      >
                        {inp.options.map((o) => (
                          <option key={o.value} value={o.value}>{o.label}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        className="w-56 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-sm focus:border-brand-400 focus:outline-none"
                        placeholder={inp.placeholder}
                        value={values[agent.id]?.[inp.key] || ''}
                        onChange={(e) => setValues((v) => ({ ...v, [agent.id]: { ...v[agent.id], [inp.key]: e.target.value } }))}
                      />
                    )}
                  </label>
                ))}
              </div>
            )}
          </div>
          <Button variant="ai" icon={Play} loading={running === agent.id} onClick={run}>
            Run agent
          </Button>
        </div>

        <div className="pt-5">
          {running === agent.id ? (
            <div className="space-y-3">
              {['Reading live hospital data', 'Reasoning with Gemini', 'Publishing results & audit record'].map((s, i) => (
                <div key={s} className="flex items-center gap-3 text-sm text-zinc-500" style={{ opacity: 1 - i * 0.25 }}>
                  <span className="h-2 w-2 animate-pulse rounded-full bg-ai-500" /> {s}…
                </div>
              ))}
            </div>
          ) : !result ? (
            <EmptyState icon={Zap} title="Not run yet" hint="Run the agent to see what it found and what it did." />
          ) : result.error ? (
            <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
              <CircleAlert className="mt-0.5 h-4 w-4" /> {result.error}
            </div>
          ) : (
            <div className="space-y-5 animate-fade-in">
              <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">Ran at {result.at}</div>

              {/* Key metrics */}
              <div className="flex flex-wrap gap-3">
                {out?.readiness_score !== undefined && <Metric label="Readiness" value={`${out.readiness_score}%`} />}
                {out?.occupancy_rate !== undefined && <Metric label="Bed occupancy" value={`${out.occupancy_rate}%`} />}
                {out?.ot_utilization !== undefined && <Metric label="OT utilisation" value={`${out.ot_utilization}%`} />}
                {out?.total_count !== undefined && <Metric label="Surgical claims" value={out.total_count} />}
                {out?.asa_class && <Metric label="ASA class" value={out.asa_class} />}
                {out?.scan_id && <Metric label="Order id" value={out.scan_id} />}
              </div>

              {summary && (
                <div className="rounded-xl border border-ai-100 bg-ai-50/50 px-4 py-3">
                  <div className="mb-1 flex items-center gap-1.5 text-[13px] font-medium text-ai-700">
                    <Brain className="h-3.5 w-3.5" /> Agent conclusion
                  </div>
                  <div className="studio-md text-sm text-zinc-700">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{String(summary)}</ReactMarkdown>
                  </div>
                </div>
              )}

              {Array.isArray(out?.checkpoints) && (
                <ul className="divide-y divide-zinc-100 rounded-xl border border-zinc-200">
                  {out.checkpoints.map((c, i) => (
                    <li key={i} className="flex items-center justify-between gap-3 px-4 py-2.5 text-sm">
                      <span className="text-ink">{c.name}</span>
                      <StatusBadge status={c.status || (c.ready ? 'VERIFIED' : 'PENDING')} />
                    </li>
                  ))}
                </ul>
              )}

              {Array.isArray(out?.operation_claims) && out.operation_claims.length > 0 && (
                <ul className="divide-y divide-zinc-100 rounded-xl border border-zinc-200">
                  {out.operation_claims.map((c, i) => (
                    <li key={i} className="flex items-center justify-between gap-3 px-4 py-2.5 text-sm">
                      <span className="text-ink">{c.patient_name || c.patient_id} — {c.procedure_name || c.description || c.procedure_code}</span>
                      <StatusBadge status={c.preauth_status || c.status || c.decision} />
                    </li>
                  ))}
                </ul>
              )}

              {steps && (
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  {(
                    [
                      ['Sense', Eye, steps.sense],
                      ['Plan', Brain, steps.plan],
                      ['Act', Zap, steps.act],
                    ] as const
                  ).map(([label, Icon, items]) => (
                    <div key={label} className="rounded-xl bg-zinc-50 p-3.5">
                      <div className="mb-2 flex items-center gap-1.5 text-[13px] font-medium text-zinc-700">
                        <Icon className="h-3.5 w-3.5 text-zinc-400" /> {label}
                      </div>
                      <ul className="space-y-1.5 text-[13px] text-zinc-600">
                        {(items || []).map((s, i) => (
                          <li key={i} className="line-clamp-4">{s}</li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-zinc-200 px-4 py-2.5">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className="text-lg font-semibold text-ink">{value}</div>
    </div>
  );
}
