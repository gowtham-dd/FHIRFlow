'use client';

import React from 'react';
import Link from 'next/link';
import { Activity, ArrowRight, ChevronLeft, HeartPulse, Sparkles, Stethoscope, TestTube, UserRound } from 'lucide-react';

const ROLES = [
  {
    href: '/admin',
    name: 'Hospital admin',
    who: 'Operations & command center',
    desc: 'Capacity, OT approvals, scheduling, claims and the audit trail.',
    icon: Activity,
    tint: 'bg-brand-50 text-brand-600',
  },
  {
    href: '/doctor',
    name: 'Doctor',
    who: 'Dr. Sarah Jenkins · Cardiothoracic',
    desc: 'Surgery readiness, pre-op clearance, scans and your schedule.',
    icon: Stethoscope,
    tint: 'bg-sky-50 text-sky-600',
  },
  {
    href: '/lab',
    name: 'Lab technician',
    who: 'Diagnostics',
    desc: 'Work the scan queue and submit pre-op results.',
    icon: TestTube,
    tint: 'bg-amber-50 text-amber-600',
  },
  {
    href: '/patient',
    name: 'Patient',
    who: 'Robert Johnson',
    desc: 'Your visits, costs, care updates and the claims voice assistant.',
    icon: UserRound,
    tint: 'bg-rose-50 text-rose-500',
  },
];

export default function LoginPage() {
  return (
    <div className="flex min-h-screen flex-col">
      <header className="mx-auto flex w-full max-w-5xl items-center justify-between px-6 py-6">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white">
            <HeartPulse className="h-5 w-5" />
          </span>
          <span className="text-[15px] font-semibold text-ink">Hospital-OS</span>
        </Link>
        <Link href="/" className="inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-sm text-zinc-600 hover:bg-white hover:text-ink">
          <ChevronLeft className="h-4 w-4" /> Back to home
        </Link>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-6 pb-16 pt-6 animate-slide-up">
        <div className="max-w-xl">
          <h1 className="text-3xl font-semibold tracking-tight text-ink">Choose your workspace</h1>
          <p className="mt-2 text-[15px] text-zinc-500">
            Every workspace opens on the <span className="font-medium text-ai-700">Agentic Studio</span> — describe what you need and it does the work with the tools your role is allowed to use.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {ROLES.map((r) => {
            const Icon = r.icon;
            return (
              <Link
                key={r.href}
                href={r.href}
                className="group flex items-start gap-4 rounded-2xl border border-zinc-200 bg-white p-6 shadow-card transition hover:border-brand-300 hover:shadow-pop"
              >
                <span className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl ${r.tint}`}>
                  <Icon className="h-6 w-6" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-2">
                    <span className="text-base font-semibold text-ink">{r.name}</span>
                    <ArrowRight className="h-4 w-4 text-zinc-300 transition group-hover:translate-x-0.5 group-hover:text-brand-600" />
                  </span>
                  <span className="mt-0.5 block text-[13px] text-zinc-500">{r.who}</span>
                  <span className="mt-3 block text-sm text-zinc-600">{r.desc}</span>
                </span>
              </Link>
            );
          })}
        </div>

        <p className="mt-10 flex items-center gap-2 text-[13px] text-zinc-500">
          <Sparkles className="h-4 w-4 text-ai-500" /> Demo identities — no password needed. Every action is written to the FHIR audit trail.
        </p>
      </main>
    </div>
  );
}
