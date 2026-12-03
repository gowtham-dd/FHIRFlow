'use client';

import React from 'react';
import Link from 'next/link';
import { ArrowRight, HeartPulse } from 'lucide-react';

/** Top bar for the public landing page. Workspaces use AppShell instead. */
export default function Navbar() {
  return (
    <header className="sticky top-0 z-40 w-full border-b border-zinc-200 bg-white/85 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3.5">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white shadow-sm">
            <HeartPulse className="h-5 w-5" />
          </span>
          <span className="leading-tight">
            <span className="block text-[15px] font-semibold text-ink">Hospital-OS</span>
            <span className="hidden text-xs text-zinc-500 sm:block">Agentic hospital operating system</span>
          </span>
        </Link>
        <Link
          href="/login"
          className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-brand-700"
        >
          Open a workspace <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </header>
  );
}
