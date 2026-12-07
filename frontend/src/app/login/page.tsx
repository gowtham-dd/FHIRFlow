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
    group: 'portal',
    name: 'Hospital Admin',
    who: 'Operations & Command Center',
    desc: 'Capacity, OT approvals, scheduling, claims and audit log.',
    icon: Activity,
    tint: 'bg-brand-50 text-brand-600',
  },
  {
    userId: 'doc001',
    href: '/doctor',
    group: 'portal',
    name: 'Doctor',
    who: 'Dr. Sarah Jenkins · Cardiothoracic',
    desc: 'Surgery readiness, pre-op clearance, prescriptions and schedule.',
    icon: Stethoscope,
    tint: 'bg-sky-50 text-sky-600',
  },
  {
    userId: 'pat001',
    href: '/patient',
    group: 'portal',
    name: 'Patient',
    who: 'Robert Johnson · pat001',
    desc: 'Your OPD token status, prescriptions and care assistant.',
    icon: UserRound,
    tint: 'bg-rose-50 text-rose-500',
  },
  {
    userId: 'pharm001',
    href: '/pharmacist',
    group: 'module',
    name: 'Pharmacist Desk',
    who: 'Rohan Verma · SafeRx',
    desc: 'Review handwritten prescriptions, dosages & drug interactions.',
    icon: Pill,
    tint: 'bg-emerald-50 text-emerald-600',
  },
  {
    userId: 'recep001',
    href: '/opd',
    group: 'module',
    name: 'OPD Reception Desk',
    who: 'Smart OPD Queue',
    desc: 'Booked + walk-in tokens, wait-time estimates & doctor rebalancing.',
    icon: Clock,
    tint: 'bg-violet-50 text-violet-600',
  },
];

const ROLE_ROUTE: Record<string, string> = {
  ADMIN: '/admin',
  DOCTOR: '/doctor',
  PATIENT: '/patient',
  PHARMACIST: '/pharmacist',
  RECEPTIONIST: '/opd',
};

export default function LoginPage() {
  const router = useRouter();
  const [userIdInput, setUserIdInput] = useState('pat001');
  const [passwordInput, setPasswordInput] = useState('demo');
  const [submitting, setSubmitting] = useState(false);
  const [loadingIdx, setLoadingIdx] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleCredentialLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!userIdInput.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const user = await loginDemoUser(userIdInput.trim(), passwordInput);
      router.push(ROLE_ROUTE[user.role] || '/patient');
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Invalid User ID or password');
    } finally {
      setSubmitting(false);
    }
  };

  const handleSelectRole = async (idx: number, userId: string, href: string) => {
    setLoadingIdx(idx);
    setError(null);
    try {
      await loginDemoUser(userId, 'demo');
      router.push(href);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Could not sign in. Please check that the server is running.');
    } finally {
      setLoadingIdx(null);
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
          <h1 className="text-3xl font-semibold tracking-tight text-ink">Sign in to Hospital-OS</h1>
          <p className="mt-2 text-[15px] text-zinc-500">
            Sign in with your account credentials or choose a role workspace below.
          </p>
        </div>

        <form onSubmit={handleCredentialLogin} className="mt-6 grid grid-cols-1 gap-3 rounded-2xl border border-zinc-200 bg-white p-5 shadow-card sm:grid-cols-4 sm:items-end">
          <div>
            <label className="block text-xs font-medium text-zinc-600">User ID</label>
            <input
              value={userIdInput}
              onChange={(e) => setUserIdInput(e.target.value)}
              placeholder="e.g. pat001, doc001, admin001"
              className="mt-1 w-full rounded-xl border border-zinc-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-zinc-600">Password</label>
            <input
              type="password"
              value={passwordInput}
              onChange={(e) => setPasswordInput(e.target.value)}
              placeholder="demo"
              className="mt-1 w-full rounded-xl border border-zinc-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
            />
          </div>
          <div className="text-xs text-zinc-500 sm:pb-2">
            Demo password: <code className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-700">demo</code>
          </div>
          <button
            type="submit"
            disabled={submitting || loadingIdx !== null}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-brand-700 disabled:opacity-60"
          >
            {submitting ? 'Signing in...' : 'Sign In'} <ArrowRight className="h-4 w-4" />
          </button>
        </form>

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

        <div className="mt-8 space-y-6">
          <div>
            <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-zinc-400">Care &amp; Operations Portals</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              {ROLES.filter((r) => r.group === 'portal').map((r) => {
                const idx = ROLES.indexOf(r);
                const Icon = r.icon;
                const busy = loadingIdx === idx;
                return (
                  <button
                    key={r.userId}
                    type="button"
                    disabled={loadingIdx !== null || submitting}
                    onClick={() => handleSelectRole(idx, r.userId, r.href)}
                    className="group flex items-start gap-4 rounded-2xl border border-zinc-200 bg-white p-5 text-left shadow-card transition hover:border-brand-300 hover:shadow-pop disabled:opacity-60"
                  >
                    <span className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl ${r.tint}`}>
                      <Icon className="h-5 w-5" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center justify-between gap-2">
                        <span className="text-base font-semibold text-ink">
                          {r.name} {busy ? '· Signing in...' : ''}
                        </span>
                        <ArrowRight className="h-4 w-4 text-zinc-300 transition group-hover:translate-x-0.5 group-hover:text-brand-600" />
                      </span>
                      <span className="mt-0.5 block text-xs text-zinc-500">{r.who}</span>
                      <span className="mt-2.5 block text-xs text-zinc-600">{r.desc}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-zinc-400">Specialty Desks</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              {ROLES.filter((r) => r.group === 'module').map((r) => {
                const idx = ROLES.indexOf(r);
                const Icon = r.icon;
                const busy = loadingIdx === idx;
                return (
                  <button
                    key={r.userId}
                    type="button"
                    disabled={loadingIdx !== null || submitting}
                    onClick={() => handleSelectRole(idx, r.userId, r.href)}
                    className="group flex items-start gap-4 rounded-2xl border border-zinc-200 bg-white p-5 text-left shadow-card transition hover:border-brand-300 hover:shadow-pop disabled:opacity-60"
                  >
                    <span className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl ${r.tint}`}>
                      <Icon className="h-5 w-5" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center justify-between gap-2">
                        <span className="text-base font-semibold text-ink">
                          {r.name} {busy ? '· Signing in...' : ''}
                        </span>
                        <ArrowRight className="h-4 w-4 text-zinc-300 transition group-hover:translate-x-0.5 group-hover:text-brand-600" />
                      </span>
                      <span className="mt-0.5 block text-xs text-zinc-500">{r.who}</span>
                      <span className="mt-2.5 block text-xs text-zinc-600">{r.desc}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
