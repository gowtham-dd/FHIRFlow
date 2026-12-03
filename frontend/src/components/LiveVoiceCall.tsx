'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, CircleAlert, Loader2, Mic, MicOff, PhoneOff, ShieldCheck, Sparkles, XCircle } from 'lucide-react';
import { PendingVoiceCall, sendVoiceResponse, voiceSocketUrl } from '@/lib/api';
import { MicCapture, PcmPlayer } from '@/lib/liveAudio';
import { Button, cx } from './ui';

type CallState = 'connecting' | 'live' | 'ended' | 'error';

interface Line {
  role: 'agent' | 'patient';
  text: string;
}

function Waveform({ level, active, tone }: { level: number; active: boolean; tone: 'ai' | 'brand' }) {
  const bars = [0.45, 0.75, 1, 0.8, 0.55, 0.9, 0.6];
  const scale = active ? Math.min(1, 0.25 + level * 6) : 0.15;
  return (
    <div className="flex h-12 items-center justify-center gap-1.5">
      {bars.map((b, i) => (
        <span
          key={i}
          className={cx('w-1.5 rounded-full transition-[height] duration-150', tone === 'ai' ? 'bg-ai-500' : 'bg-brand-500')}
          style={{ height: `${Math.max(6, b * scale * 48)}px` }}
        />
      ))}
    </div>
  );
}

export default function LiveVoiceCall({
  call,
  lang = 'en',
  onClose,
}: {
  call: PendingVoiceCall;
  lang?: string;
  onClose: (decision: string | null) => void;
}) {
  const [state, setState] = useState<CallState>('connecting');
  const [error, setError] = useState<string | null>(null);
  const [lines, setLines] = useState<Line[]>([]);
  const [decision, setDecision] = useState<{ decision: string; notes?: string } | null>(null);
  const [muted, setMuted] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [agentLevel, setAgentLevel] = useState(0);
  const [agentSpeaking, setAgentSpeaking] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const wsRef = useRef<WebSocket | null>(null);
  const micRef = useRef<MicCapture | null>(null);
  const playerRef = useRef<PcmPlayer | null>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);

  const appendLine = useCallback((role: Line['role'], text: string) => {
    setLines((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.role === role) {
        const next = [...prev];
        next[next.length - 1] = { role, text: (last.text + text).replace(/\s+/g, ' ') };
        return next;
      }
      return [...prev, { role, text: text.trimStart() }];
    });
  }, []);

  const teardown = useCallback(() => {
    micRef.current?.stop();
    micRef.current = null;
    playerRef.current?.close();
    playerRef.current = null;
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: 'end' }));
      } catch {
        /* closing */
      }
      ws.close();
    }
  }, []);

  // Connect once on mount
  useEffect(() => {
    let cancelled = false;
    const player = new PcmPlayer(24000);
    playerRef.current = player;

    const ws = new WebSocket(voiceSocketUrl(call.workflow_id, lang));
    ws.binaryType = 'arraybuffer';
    wsRef.current = ws;

    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') {
        player.play(ev.data as ArrayBuffer);
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === 'ready') {
        try {
          await player.resume();
          const mic = new MicCapture();
          micRef.current = mic;
          await mic.start(
            (pcm) => {
              if (ws.readyState === WebSocket.OPEN) ws.send(pcm);
            },
            (lvl) => setMicLevel(lvl),
          );
          if (!cancelled) setState('live');
        } catch {
          setError('Microphone permission is needed for the call. You can still answer with the buttons below.');
          setState('error');
        }
      } else if (msg.type === 'transcript') {
        appendLine(msg.role, msg.text);
      } else if (msg.type === 'interrupted') {
        player.flush();
      } else if (msg.type === 'decision') {
        setDecision({ decision: msg.decision, notes: msg.notes });
      } else if (msg.type === 'error') {
        setError(msg.message);
        setState('error');
      } else if (msg.type === 'ended') {
        setState((s) => (s === 'error' ? s : 'ended'));
      }
    };
    ws.onerror = () => {
      setError('Could not connect to the voice service. Check that the API server is running.');
      setState('error');
    };
    ws.onclose = () => {
      micRef.current?.stop();
      setState((s) => (s === 'live' || s === 'connecting' ? 'ended' : s));
    };

    return () => {
      cancelled = true;
      teardown();
    };
  }, [call.workflow_id, lang, appendLine, teardown]);

  // Agent level meter + call timer
  useEffect(() => {
    if (state !== 'live') return;
    const t0 = Date.now();
    const id = setInterval(() => {
      const p = playerRef.current;
      if (p) {
        setAgentLevel(p.level());
        setAgentSpeaking(p.speaking);
      }
      setElapsed(Math.floor((Date.now() - t0) / 1000));
    }, 100);
    return () => clearInterval(id);
  }, [state]);

  useEffect(() => {
    transcriptRef.current?.scrollTo({ top: transcriptRef.current.scrollHeight, behavior: 'smooth' });
  }, [lines]);

  // Hang up shortly after the agent records a decision and says goodbye
  useEffect(() => {
    if (!decision) return;
    const id = setTimeout(() => {
      if (!playerRef.current?.speaking) teardown();
    }, 6000);
    return () => clearTimeout(id);
  }, [decision, teardown]);

  const toggleMute = () => {
    if (!micRef.current) return;
    micRef.current.muted = !micRef.current.muted;
    setMuted(micRef.current.muted);
  };

  const answerManually = async (choice: 'YES' | 'NO') => {
    await sendVoiceResponse(call.workflow_id, choice);
    setDecision({ decision: choice, notes: 'Answered with the on-screen button' });
    teardown();
    setState('ended');
  };

  const hangUp = () => {
    teardown();
    onClose(decision?.decision ?? null);
  };

  const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const ss = String(elapsed % 60).padStart(2, '0');

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-900/45 p-4 backdrop-blur-[2px] animate-fade-in">
      <div className="flex max-h-[92vh] w-full max-w-lg flex-col overflow-hidden rounded-3xl border border-zinc-200 bg-white shadow-pop animate-slide-up">
        {/* Header */}
        <div className="bg-gradient-to-b from-ai-50 to-white px-6 pt-6 pb-4 text-center">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-ai-600 text-white shadow-sm">
            <Sparkles className="h-6 w-6" />
          </div>
          <h3 className="mt-3 text-lg font-semibold text-ink">Claims Assistant</h3>
          <p className="text-[13px] text-zinc-500">
            About claim <span className="font-medium text-zinc-700">{call.claim_id || call.workflow_id}</span>
            {state === 'live' && <span className="ml-2 font-mono text-zinc-400">{mm}:{ss}</span>}
          </p>

          <div className="mt-4">
            {state === 'connecting' && (
              <div className="flex h-12 items-center justify-center gap-2 text-sm text-zinc-500">
                <Loader2 className="h-4 w-4 animate-spin text-ai-500" /> Connecting securely…
              </div>
            )}
            {state === 'live' && (
              <>
                <Waveform level={agentSpeaking ? agentLevel : micLevel} active tone={agentSpeaking ? 'ai' : 'brand'} />
                <p className="mt-1 text-xs font-medium text-zinc-500">
                  {agentSpeaking ? 'Assistant is speaking — you can interrupt anytime' : muted ? 'You are muted' : 'Listening…'}
                </p>
              </>
            )}
            {state === 'ended' && <p className="text-sm text-zinc-500">Call ended</p>}
          </div>
        </div>

        {/* Transcript */}
        <div ref={transcriptRef} className="min-h-[140px] flex-1 space-y-2.5 overflow-y-auto border-y border-zinc-100 bg-zinc-50/60 px-5 py-4">
          {lines.length === 0 ? (
            <p className="py-6 text-center text-[13px] text-zinc-400">The live transcript will appear here.</p>
          ) : (
            lines.map((l, i) => (
              <div key={i} className={cx('flex', l.role === 'patient' ? 'justify-end' : 'justify-start')}>
                <div
                  className={cx(
                    'max-w-[85%] rounded-2xl px-3.5 py-2 text-[14px] leading-relaxed',
                    l.role === 'patient' ? 'rounded-br-md bg-brand-600 text-white' : 'rounded-bl-md border border-zinc-200 bg-white text-zinc-700',
                  )}
                >
                  {l.text}
                </div>
              </div>
            ))
          )}
        </div>

        {/* Outcome / error */}
        <div className="space-y-3 px-6 py-4">
          {decision && (
            <div
              className={cx(
                'flex items-start gap-3 rounded-xl border px-4 py-3 text-[13px]',
                decision.decision === 'YES' ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-amber-200 bg-amber-50 text-amber-800',
              )}
            >
              {decision.decision === 'YES' ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" /> : <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />}
              <div>
                <div className="font-semibold">
                  {decision.decision === 'YES' ? 'You agreed to correct and resubmit the claim' : 'The claim will go to a person for manual review'}
                </div>
                {decision.notes && <div className="mt-0.5 opacity-80">{decision.notes}</div>}
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-[13px] text-rose-700">
              <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!decision && (
            <div className="rounded-xl bg-zinc-50 px-4 py-3">
              <p className="text-xs text-zinc-500">Prefer not to talk? Answer here instead:</p>
              <div className="mt-2 flex gap-2">
                <Button size="sm" variant="success" icon={CheckCircle2} onClick={() => answerManually('YES')}>
                  Yes, correct it
                </Button>
                <Button size="sm" variant="secondary" icon={XCircle} onClick={() => answerManually('NO')}>
                  No, send for review
                </Button>
              </div>
            </div>
          )}

          <div className="flex items-center justify-center gap-3 pt-1">
            {state === 'live' && (
              <button
                onClick={toggleMute}
                className={cx(
                  'flex h-12 w-12 items-center justify-center rounded-full border transition',
                  muted ? 'border-amber-200 bg-amber-50 text-amber-700' : 'border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50',
                )}
                aria-label={muted ? 'Unmute' : 'Mute'}
              >
                {muted ? <MicOff className="h-5 w-5" /> : <Mic className="h-5 w-5" />}
              </button>
            )}
            <button
              onClick={hangUp}
              className="flex h-12 items-center gap-2 rounded-full bg-rose-600 px-6 text-sm font-medium text-white shadow-sm transition hover:bg-rose-700"
            >
              <PhoneOff className="h-4 w-4" /> {state === 'ended' || state === 'error' ? 'Close' : 'End call'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
