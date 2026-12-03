'use client';

import React from 'react';
import Link from 'next/link';
import { Activity, ArrowRight, Mic, Sparkles, Stethoscope, TestTube, UserRound } from 'lucide-react';
import Navbar from '@/components/Navbar';
import PortfolioHero from '@/components/PortfolioHero';
import PortfolioMetricsCharts from '@/components/PortfolioMetricsCharts';
import PortfolioArchitecture from '@/components/PortfolioArchitecture';

const HIGHLIGHTS = [
  {
    icon: Sparkles,
    title: 'One Agentic Studio per role',
    body: 'Type what you need. Gemini plans it and calls the same hospital tools your role can use, then shows each step it took.',
    tint: 'bg-ai-50 text-ai-600',
  },
  {
    icon: Mic,
    title: 'Real-time voice with patients',
    body: 'When a claim is rejected, the claims assistant calls the patient over the Gemini Live API. It is a natural two-way conversation that can be interrupted at any time.',
    tint: 'bg-brand-50 text-brand-600',
  },
  {
    icon: Activity,
    title: 'Event-driven and audited',
    body: 'Lab, doctor, admin and patient views stay in sync through the event bus. Every action is written as a FHIR AuditEvent.',
    tint: 'bg-amber-50 text-amber-600',
  },
];

const ROLES = [
  { icon: Activity, name: 'Admin', desc: 'Capacity, approvals, claims' },
  { icon: Stethoscope, name: 'Doctor', desc: 'Readiness, scans, schedule' },
  { icon: TestTube, name: 'Lab', desc: 'Work queue, results' },
  { icon: UserRound, name: 'Patient', desc: 'Care, costs, voice calls' },
];

export default function Home() {
  return (
    <div className="flex min-h-screen flex-col">
      <Navbar />

      <main className="mx-auto w-full max-w-6xl flex-1 space-y-16 px-6 py-10">
        <PortfolioHero />

        <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {HIGHLIGHTS.map((h) => {
            const Icon = h.icon;
            return (
              <div key={h.title} className="rounded-2xl border border-zinc-200 bg-white p-6 shadow-card">
                <span className={`flex h-10 w-10 items-center justify-center rounded-xl ${h.tint}`}>
                  <Icon className="h-5 w-5" />
                </span>
                <h3 className="mt-4 text-base font-semibold text-ink">{h.title}</h3>
                <p className="mt-1.5 text-sm text-zinc-600">{h.body}</p>
              </div>
            );
          })}
        </section>

        <PortfolioMetricsCharts />
        <PortfolioArchitecture />

        <section className="rounded-3xl bg-brand-700 p-8 text-white sm:p-12">
          <div className="flex flex-col gap-8 lg:flex-row lg:items-center lg:justify-between">
            <div className="max-w-lg">
              <h2 className="text-2xl font-semibold sm:text-3xl">Four workspaces, one platform</h2>
              <p className="mt-2 text-brand-100">Choose a role to open its workspace. Each one starts in the Agentic Studio.</p>
              <Link
                href="/login"
                className="mt-6 inline-flex items-center gap-2 rounded-xl bg-white px-5 py-3 text-sm font-medium text-brand-800 shadow-sm transition hover:bg-brand-50"
              >
                Open a workspace <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
            <div className="grid grid-cols-2 gap-3">
              {ROLES.map((r) => {
                const Icon = r.icon;
                return (
                  <div key={r.name} className="rounded-2xl bg-white/10 p-4 ring-1 ring-white/15">
                    <Icon className="h-5 w-5 text-brand-100" />
                    <div className="mt-2 text-sm font-semibold">{r.name}</div>
                    <div className="text-[13px] text-brand-100">{r.desc}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-zinc-200 bg-white py-6 text-center text-[13px] text-zinc-500">
        Hospital-OS · HL7 FHIR R4 · LangGraph · Google Gemini
      </footer>
    </div>
  );
}
