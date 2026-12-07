'use client';

import React, { useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import {
  Activity,
  ArrowRight,
  ChevronLeft,
  Clock,
  HeartPulse,
  Pill,
  PlayCircle,
  Stethoscope,
  UserRound,
} from 'lucide-react';
import { loginDemoUser } from '@/lib/auth';
import { startGlobalProductTour } from '@/components/GuidedTourOverlay';

const ROLES = [
  {
    userId: 'admin001',
    href: '/admin',
    name: 'Hospital admin',
    who: 'Operations & command center',
    desc: 'Capacity, OT approvals, scheduling, claims and the audit trail.',
    icon: Activity,
    tint: 'bg-brand-50 text-brand-600',
  },
  {
    userId: 'doc001',
    href: '/doctor',
    name: 'Doctor',
    who: 'Dr. Sarah Jenkins · Cardiothoracic',
    desc: 'Surgery readiness, pre-op clearance, Rx confirmation and schedule.',
    icon: Stethoscope,
    tint: 'bg-sky-50 text-sky-600',
  },
  {
    userId: 'pat001',
    href: '/patient',
    name: 'Patient',
    who: 'Aarav Sharma · pat001',
    desc: 'Your OPD token status, prescriptions and care voice assistant.',
    icon: UserRound,
    tint: 'bg-rose-50 text-rose-500',
  },
  {
    userId: 'pharm001',
    href: '/pharmacist',
    name: 'Pharmacist (PSID-02)',
    who: 'Rohan Verma · SafeRx',
    desc: 'Digitize handwritten Rx, verify low-confidence OCR & drug interactions.',
    icon: Pill,
    tint: 'bg-emerald-50 text-emerald-600',
  },
  {
    userId: 'recep001',
    href: '/opd',
    name: 'OPD Queue Desk (PSID-01)',
    who: 'Smart OPD & Wait-Time',
    desc: 'Booked + walk-in tokens, ML wait prediction & late-doctor rebalancing.',
    icon: Clock,
    tint: 'bg-violet-50 text-violet-600',
  },
];

export default function LoginPage() {
  const router = useRouter();
  const [loadingIdx, setLoadingIdx] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSelectRole = async (idx: number, userId: string, href: string) => {
    setLoadingIdx(idx);
    setError(null);
    try {
      await loginDemoUser(userId, 'demo');
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Backend auth unavailable — opening workspace');
    } finally {
      setLoadingIdx(null);
      router.push(href);
    }
  };

  return (
    <div className="flex min-h-screen flex-col">
      <header className="mx-auto flex w-full max-w-5xl items-center justify-between px-6 py-6">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white">
            <HeartPulse className="h-5 w-5" />
          </span>
          <span className="text-[15px] font-semibold text-ink">Hospital-OS · FHIRFlow 2.0</span>
        </Link>
        <Link href="/" className="inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-sm text-zinc-600 hover:bg-white hover:text-ink">
          <ChevronLeft className="h-4 w-4" /> Back to home
        </Link>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-6 pb-16 pt-6 animate-slide-up">
        <div className="max-w-2xl">
          <h1 className="text-3xl font-semibold tracking-tight text-ink">Sign in to a role workspace</h1>
          <p className="mt-2 text-[15px] text-zinc-500">
            Selecting a role issues a signed <span className="font-medium text-ink">JWT session token</span> enforced on every FastAPI route and audit log.
          </p>
        </div>

        <button
          type="button"
          onClick={() => startGlobalProductTour(router, false)}
          className="mt-6 flex w-full items-center justify-between gap-4 rounded-2xl border border-brand-200 bg-brand-50/70 p-5 text-left transition hover:border-brand-400 hover:bg-brand-50"
        >
          <div className="flex items-center gap-3.5">
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-brand-600 text-white shadow-sm">
              <PlayCircle className="h-6 w-6" />
            </span>
            <div>
              <div className="text-base font-semibold text-ink">Start Cross-Portal Guided Tour</div>
              <div className="text-xs text-zinc-600">
                Walks you live through the real /opd, /doctor, /patient, /pharmacist, and /admin portals with a spotlight cursor &amp; step notes.
              </div>
            </div>
          </div>
          <ArrowRight className="h-5 w-5 shrink-0 text-brand-600" />
        </button>

        {error && (
          <div className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {error}
          </div>
        )}

        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {ROLES.map((r, idx) => {
            const Icon = r.icon;
            const busy = loadingIdx === idx;
            return (
              <button
                key={`${r.href}-${idx}`}
                type="button"
                disabled={loadingIdx !== null}
                onClick={() => handleSelectRole(idx, r.userId, r.href)}
                className="group flex items-start gap-4 rounded-2xl border border-zinc-200 bg-white p-6 text-left shadow-card transition hover:border-brand-300 hover:shadow-pop disabled:opacity-60"
              >
                <span className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl ${r.tint}`}>
                  <Icon className="h-6 w-6" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-2">
                    <span className="text-base font-semibold text-ink">
                      {r.name} {busy ? '· Signing in...' : ''}
                    </span>
                    <ArrowRight className="h-4 w-4 text-zinc-300 transition group-hover:translate-x-0.5 group-hover:text-brand-600" />
                  </span>
                  <span className="mt-0.5 block text-[13px] text-zinc-500">{r.who}</span>
                  <span className="mt-3 block text-sm text-zinc-600">{r.desc}</span>
                </span>
              </button>
            );
          })}
        </div>
      </main>
    </div>
  );
}
