'use client';

import React, { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  ArrowUp, Check, ChevronDown, CircleAlert, Loader2, PenLine, RotateCcw, Sparkles, Square, Terminal, Wrench,
} from 'lucide-react';
import { authFetch, getStoredToken, loginDemoUser } from '@/lib/auth';
import { StudioRole, StudioStep, StudioTurn, fetchStudioCapabilities, humanizeTool, streamStudio } from '@/lib/studio';
import { Badge, cx } from './ui';

export interface StudioSuggestion {
  label: string;
  prompt: string;
  icon?: React.ElementType;
}

const ROLE_GREETING: Record<StudioRole, { title: string; sub: string }> = {
  ADMIN: {
    title: 'What do you need done today?',
    sub: 'Ask in plain words. The studio checks capacity, approves requests, schedules operations, runs agents and reports back with what it did.',
  },
  DOCTOR: {
    title: 'Good to see you, Dr. Jenkins.',
    sub: 'Ask about your patients, readiness, schedule or scans. The studio can book, order and run your clinical agents for you.',
  },
  LAB_TECH: {
    title: 'What is on the bench today?',
    sub: 'Ask for the pending queue, complete scans or submit results. Doctors are updated automatically.',
  },
  PATIENT: {
    title: 'Hi Robert, how can I help?',
    sub: 'Ask about your care plan, visits, costs or a symptom. I explain things simply and can update your preferences.',
  },
};

function storageKey(role: StudioRole) {
  return `hospital-os.studio.${role}`;
}

function StepRow({ step }: { step: StudioStep }) {
  return (
    <li className="flex items-start gap-2.5 py-1.5">
      <span
        className={cx(
          'mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full',
          step.status === 'running' && 'bg-ai-100 text-ai-600',
          step.status === 'ok' && 'bg-emerald-100 text-emerald-700',
          step.status === 'error' && 'bg-rose-100 text-rose-700',
        )}
      >
        {step.status === 'running' ? (
          <Loader2 className="h-3 w-3 animate-spin" />
        ) : step.status === 'ok' ? (
          <Check className="h-3 w-3" />
        ) : (
          <CircleAlert className="h-3 w-3" />
        )}
      </span>
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[13px] font-medium text-zinc-800">{humanizeTool(step.tool)}</span>
          {step.writes && (
            <Badge tone="warning">
              <PenLine className="h-3 w-3" /> changes data
            </Badge>
          )}
        </div>
        {Object.keys(step.args || {}).length > 0 && (
          <div className="mt-0.5 truncate font-mono text-[11.5px] text-zinc-500">
            {Object.entries(step.args)
              .map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`)
              .join(' · ')}
          </div>
        )}
        {step.preview && <div className="mt-0.5 break-all text-xs text-zinc-500 line-clamp-2">→ {step.preview}</div>}
      </div>
    </li>
  );
}

function AssistantTurn({ turn }: { turn: StudioTurn }) {
  const [userOpen, setUserOpen] = useState<boolean | null>(null);
  const steps = turn.steps || [];
  const running = steps.some((s) => s.status === 'running');
  // Show the trace while the agent works; collapse long traces once it answers.
  const open = userOpen ?? (!!turn.pending || steps.length <= 2);
  const setOpen = (fn: (o: boolean) => boolean) => setUserOpen(fn(open));

  return (
    <div className="flex gap-3">
      <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-ai-600 text-white shadow-sm">
        <Sparkles className="h-4 w-4" />
      </span>
      <div className="min-w-0 flex-1 space-y-2.5">
        {steps.length > 0 && (
          <div className="overflow-hidden rounded-xl border border-ai-100 bg-ai-50/50">
            <button
              onClick={() => setOpen((o) => !o)}
              className="flex w-full items-center gap-2 px-3.5 py-2 text-left text-[13px] font-medium text-ai-700"
            >
              <Wrench className="h-3.5 w-3.5" />
              {running ? 'Checking records…' : `Checked ${steps.length} record${steps.length > 1 ? 's' : ''}`}
              <ChevronDown className={cx('ml-auto h-4 w-4 transition', open && 'rotate-180')} />
            </button>
            {open && (
              <ul className="border-t border-ai-100 px-3.5 py-1.5">
                {steps.map((s, i) => (
                  <StepRow key={i} step={s} />
                ))}
              </ul>
            )}
          </div>
        )}

        {turn.pending && !turn.text && steps.length === 0 && (
          <div className="flex items-center gap-2 text-sm text-zinc-500">
            <Loader2 className="h-4 w-4 animate-spin text-ai-500" /> Thinking…
          </div>
        )}

        {turn.text && (
          <div className="studio-md text-[14.5px] leading-relaxed text-zinc-700">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{turn.text}</ReactMarkdown>
          </div>
        )}

        {turn.error && (
          <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-[13px] text-rose-700">
            <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{turn.error}</span>
          </div>
        )}
      </div>
    </div>
  );
}

export default function AgenticStudio({
  role,
  suggestions,
  context,
  onDataChanged,
  heightClass = 'h-[calc(100vh-8.5rem)]',
}: {
  role: StudioRole;
  suggestions: StudioSuggestion[];
  context?: Record<string, string | number>;
  /** Called after the agent ran a tool that changes data, so the page can refresh. */
  onDataChanged?: () => void;
  /** Height of the studio panel; defaults to filling the viewport under the top bar. */
  heightClass?: string;
}) {
  const [turns, setTurns] = useState<StudioTurn[]>(() => {
    if (typeof window === 'undefined') return [];
    try {
      return JSON.parse(sessionStorage.getItem(storageKey(role)) || '[]');
    } catch {
      return [];
    }
  });
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [codeMode, setCodeMode] = useState(false);
  const [toolCount, setToolCount] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const greeting = ROLE_GREETING[role];

  useEffect(() => {
    fetchStudioCapabilities(role).then((t) => setToolCount(t.length));
  }, [role]);

  useEffect(() => {
    if (busy) return;
    try {
      sessionStorage.setItem(storageKey(role), JSON.stringify(turns.slice(-30)));
    } catch {
      /* ignore */
    }
  }, [turns, busy, role]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns]);

  const updateLast = (fn: (t: StudioTurn) => StudioTurn) =>
    setTurns((prev) => {
      const next = [...prev];
      next[next.length - 1] = fn(next[next.length - 1]);
      return next;
    });

  const send = async (text: string) => {
    const message = text.trim();
    if (!message || busy) return;
    const history = turns;
    setInput('');
    setBusy(true);
    setTurns((prev) => [...prev, { role: 'user', text: message }, { role: 'assistant', text: '', steps: [], pending: true }]);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let changedData = false;
    if (codeMode) {
      try {
        if (!getStoredToken()) {
          await loginDemoUser(role === 'DOCTOR' ? 'doc001' : role === 'PATIENT' ? 'pat001' : 'admin001', 'demo');
        }
        const res = await authFetch('/api/admin/code-mode', {
          method: 'POST',
          body: JSON.stringify({ command: message, context }),
        });
        const d = await res.json();
        const mappedSteps: StudioStep[] = (d.steps || []).map((st: { tool?: string; args?: Record<string, unknown>; writes?: boolean; result?: { ok?: boolean; data?: unknown; error?: string }; preview?: string }) => {
          if (st.writes) changedData = true;
          const ok = st.result ? !!st.result.ok : true;
          const previewText = st.preview || (st.result?.data ? JSON.stringify(st.result.data).slice(0, 140) : st.result?.error || 'Done');
          return {
            tool: st.tool || 'code_mode',
            args: st.args || {},
            writes: !!st.writes,
            status: ok ? 'ok' : 'error',
            preview: previewText,
          };
        });
        updateLast((t) => ({
          ...t,
          pending: false,
          steps: mappedSteps,
          text: d.reply || d.error || 'Executed.',
        }));
      } catch {
        updateLast((t) => ({ ...t, pending: false, error: 'Code Mode execution failed. Ensure FastAPI backend is running on port 5000.' }));
      } finally {
        setBusy(false);
        abortRef.current = null;
        if (changedData) onDataChanged?.();
        inputRef.current?.focus();
      }
      return;
    }

    try {
      await streamStudio({
        role,
        message,
        history,
        context,
        signal: ctrl.signal,
        onEvent: (e) => {
          if (e.type === 'step') {
            if (e.writes) changedData = true;
            updateLast((t) => ({
              ...t,
              steps: [...(t.steps || []), { tool: e.tool, args: e.args, writes: e.writes, label: e.label, status: 'running' }],
            }));
          } else if (e.type === 'tool_result') {
            updateLast((t) => {
              const steps = [...(t.steps || [])];
              for (let i = steps.length - 1; i >= 0; i--) {
                if (steps[i].tool === e.tool && steps[i].status === 'running') {
                  steps[i] = { ...steps[i], status: e.ok ? 'ok' : 'error', preview: e.preview };
                  break;
                }
              }
              return { ...t, steps };
            });
          } else if (e.type === 'message') {
            updateLast((t) => ({ ...t, text: e.text }));
          } else if (e.type === 'error') {
            updateLast((t) => ({ ...t, error: e.message }));
          }
        },
      });
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        updateLast((t) => ({ ...t, error: 'Could not reach the Hospital-OS backend. Is the API server running on port 5000?' }));
      }
    } finally {
      updateLast((t) => ({ ...t, pending: false, steps: (t.steps || []).map((s) => (s.status === 'running' ? { ...s, status: 'error' } : s)) }));
      setBusy(false);
      abortRef.current = null;
      if (changedData) onDataChanged?.();
      inputRef.current?.focus();
    }
  };

  const stop = () => abortRef.current?.abort();
  const reset = () => {
    setTurns([]);
    sessionStorage.removeItem(storageKey(role));
  };

  // Saved chats live in sessionStorage, so render only on the client to avoid a hydration mismatch.
  const isClient = useSyncExternalStore(
    () => () => undefined,
    () => true,
    () => false,
  );
  if (!isClient) {
    return <div className={cx(heightClass, 'min-h-[460px] rounded-2xl border border-zinc-200 bg-white shadow-card')} />;
  }

  const empty = turns.length === 0;

  return (
    <div className={cx(heightClass, 'flex min-h-[460px] flex-col overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-card')}>
      {/* Header */}
      <div className="flex items-center gap-3 border-b border-zinc-100 px-5 py-3">
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-ai-50 text-ai-600">
          <Sparkles className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold text-ink">Hospital Assistant {codeMode ? '· Quick Command' : ''}</div>
          <div className="text-xs text-zinc-500">
            {codeMode
              ? 'Run direct commands across OPD Queue, Prescriptions, and Hospital Operations'
              : 'Ask in plain words to check records, schedules, or run hospital actions'}
          </div>
        </div>
        {role !== 'PATIENT' && (
          <button
            data-tour="code-mode-toggle"
            type="button"
            onClick={() => setCodeMode((v) => !v)}
            className={cx(
              'inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition',
              codeMode ? 'border-zinc-900 bg-zinc-900 text-white' : 'border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-100',
            )}
          >
            <Terminal className="h-3.5 w-3.5" /> Code Mode {codeMode ? 'ON' : 'OFF'}
          </button>
        )}
        {!empty && (
          <button onClick={reset} disabled={busy} className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800 disabled:opacity-40">
            <RotateCcw className="h-3.5 w-3.5" /> New chat
          </button>
        )}
      </div>

      {/* Conversation */}
      <div className="flex-1 overflow-y-auto">
        {empty ? (
          <div className="mx-auto flex min-h-full max-w-3xl flex-col justify-center px-5 py-8 sm:px-6">
            <h2 className="text-2xl font-semibold tracking-tight text-ink">{greeting.title}</h2>
            <p className="mt-2 max-w-xl text-[15px] text-zinc-500">{greeting.sub}</p>
            <div className="mt-8 grid gap-3 sm:grid-cols-2">
              {suggestions.map((s) => {
                const Icon = s.icon || Sparkles;
                return (
                  <button
                    key={s.label}
                    onClick={() => send(s.prompt)}
                    className="group flex items-start gap-3 rounded-xl border border-zinc-200 bg-white p-4 text-left transition hover:border-ai-300 hover:bg-ai-50/40"
                  >
                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-500 transition group-hover:bg-ai-100 group-hover:text-ai-600">
                      <Icon className="h-4 w-4" />
                    </span>
                    <span>
                      <span className="block text-sm font-medium text-ink">{s.label}</span>
                      <span className="mt-0.5 block text-[13px] text-zinc-500 line-clamp-2">{s.prompt}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6 px-5 py-6">
            {turns.map((t, i) =>
              t.role === 'user' ? (
                <div key={i} className="flex justify-end">
                  <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-brand-600 px-4 py-2.5 text-[14.5px] text-white">
                    {t.text}
                  </div>
                </div>
              ) : (
                <AssistantTurn key={i} turn={t} />
              ),
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <div className="border-t border-zinc-100 bg-zinc-50/60 px-4 py-3">
        <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-zinc-200 bg-white p-2 shadow-sm focus-within:border-ai-300 focus-within:ring-4 focus-within:ring-ai-100">
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
            placeholder="Describe what you need… (Enter to send, Shift+Enter for a new line)"
            className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent px-2.5 py-2 text-[14.5px] text-ink placeholder:text-zinc-400 focus:outline-none"
          />
          {busy ? (
            <button onClick={stop} className="flex h-10 w-10 items-center justify-center rounded-xl bg-zinc-800 text-white hover:bg-zinc-700" aria-label="Stop">
              <Square className="h-4 w-4" />
            </button>
          ) : (
            <button
              onClick={() => send(input)}
              disabled={!input.trim()}
              className="flex h-10 w-10 items-center justify-center rounded-xl bg-ai-600 text-white transition hover:bg-ai-700 disabled:bg-zinc-200 disabled:text-zinc-400"
              aria-label="Send"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          )}
        </div>
        <p className="mx-auto mt-1.5 max-w-3xl px-1 text-[11.5px] text-zinc-400">
          Actions are logged to the audit trail. Clinical and approval decisions remain yours.
        </p>
      </div>
    </div>
  );
}
