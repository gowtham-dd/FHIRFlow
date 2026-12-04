import { apiFetch, getApiBaseUrl } from './api';

export type StudioRole = 'ADMIN' | 'DOCTOR' | 'LAB_TECH' | 'PATIENT';

export interface StudioStep {
  tool: string;
  args: Record<string, unknown>;
  writes: boolean;
  label?: string;
  status: 'running' | 'ok' | 'error';
  preview?: string;
}

export interface StudioTurn {
  role: 'user' | 'assistant';
  text: string;
  steps?: StudioStep[];
  error?: string;
  pending?: boolean;
}

type StudioEvent =
  | { type: 'step'; tool: string; args: Record<string, unknown>; writes: boolean; label?: string }
  | { type: 'tool_result'; tool: string; ok: boolean; preview?: string }
  | { type: 'message'; text: string }
  | { type: 'error'; message: string }
  | { type: 'done' };

/**
 * Send one message to the Agentic Studio and stream progress.
 * `onEvent` fires for each server-sent event (tool step, result, final message).
 */
export async function streamStudio(opts: {
  role: StudioRole;
  message: string;
  history: StudioTurn[];
  context?: Record<string, string | number>;
  signal?: AbortSignal;
  onEvent: (e: StudioEvent) => void;
}) {
  const res = await apiFetch(`${getApiBaseUrl()}/api/studio/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: opts.signal,
    body: JSON.stringify({
      role: opts.role,
      message: opts.message,
      history: opts.history.filter((t) => !t.pending && t.text).map((t) => ({ role: t.role, text: t.text })),
      context: opts.context || {},
    }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Studio request failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const line = frame.split('\n').find((l) => l.startsWith('data: '));
      if (!line) continue;
      try {
        opts.onEvent(JSON.parse(line.slice(6)) as StudioEvent);
      } catch {
        /* ignore malformed frame */
      }
    }
  }
}

export async function fetchStudioCapabilities(role: StudioRole): Promise<Array<{ name: string; description: string; writes: boolean }>> {
  try {
    const res = await apiFetch(`${getApiBaseUrl()}/api/studio/capabilities?role=${role}`, { cache: 'no-store' });
    if (!res.ok) return [];
    const data = await res.json();
    return data.tools || [];
  } catch {
    return [];
  }
}

/** "decide_ot_request" -> "Decide OT request" */
export function humanizeTool(name: string): string {
  const s = name.replace(/_/g, ' ').replace(/\bot\b/gi, 'OT').replace(/\bmy\b/gi, 'my');
  return s.charAt(0).toUpperCase() + s.slice(1);
}
