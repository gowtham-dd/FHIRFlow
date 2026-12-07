'use client';

import React, { useEffect, useState } from 'react';
import { AuthUser, getStoredUser, loginDemoUser } from '@/lib/auth';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { HeartPulse, LogOut, Menu, PlayCircle, Sparkles, X } from 'lucide-react';
import { startGlobalProductTour } from './GuidedTourOverlay';
import { cx } from './ui';

export type Role = 'ADMIN' | 'DOCTOR' | 'LAB_TECH' | 'PATIENT';

export interface NavItem<T extends string = string> {
  id: T;
  label: string;
  icon: React.ElementType;
  badge?: number;
  hint?: string;
}

const ROLE_META: Record<Role, { title: string; person: string; detail: string; initials: string }> = {
  ADMIN: { title: 'Command Center', person: 'Hospital Admin', detail: 'Operations', initials: 'HA' },
  DOCTOR: { title: 'Doctor Workspace', person: 'Dr. Sarah Jenkins', detail: 'Cardiothoracic Surgery', initials: 'SJ' },
  LAB_TECH: { title: 'Lab Workspace', person: 'Lab Tech 01', detail: 'Diagnostics', initials: 'LT' },
  PATIENT: { title: 'My Care', person: 'Robert Johnson', detail: 'Patient', initials: 'RJ' },
};

export default function AppShell<T extends string>({
  role,
  nav,
  modules,
  active,
  onNavigate,
  topRight,
  children,
}: {
  role: Role;
  nav: NavItem<T>[];
  modules?: NavItem<T>[];
  active: T;
  onNavigate: (id: T) => void;
  topRight?: React.ReactNode;
  children: React.ReactNode;
}) {
  const router = useRouter();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [signedIn, setSignedIn] = useState<AuthUser | null>(null);
  useEffect(() => {
    const defaultUser: Record<Role, string> = {
      ADMIN: 'admin001',
      DOCTOR: 'doc001',
      PATIENT: 'pat001',
      LAB_TECH: 'lab001',
    };
    const stored = getStoredUser();
    if (stored && stored.role === role) {
      Promise.resolve().then(() => setSignedIn(stored));
    } else {
      loginDemoUser(defaultUser[role], 'demo')
        .then((u) => setSignedIn(u))
        .catch(() => setSignedIn(stored));
    }
  }, [role]);
  const base = ROLE_META[role];
  // Show the actual signed-in person, not a hardcoded demo name
  const meta = signedIn && signedIn.role === role
    ? { ...base, person: signedIn.name, initials: signedIn.name.replace(/^Dr\.\s*/, '').split(/\s+/).map((w) => w[0]).join('').slice(0, 2).toUpperCase() }
    : base;
  const activeItem = nav.find((n) => n.id === active) || modules?.find((m) => m.id === active);

  const sidebar = (
    <div className="flex h-full flex-col">
      <Link href="/" className="flex items-center gap-2.5 px-5 h-16 shrink-0">
        <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white shadow-sm">
          <HeartPulse className="h-5 w-5" />
        </span>
        <div className="leading-tight">
          <div className="text-[15px] font-semibold text-ink">Hospital-OS</div>
          <div className="text-xs text-zinc-500">{meta.title}</div>
        </div>
      </Link>

      <nav className="flex-1 overflow-y-auto px-3 py-2 space-y-0.5">
        {nav.map((item, i) => {
          const Icon = item.icon;
          const isActive = item.id === active;
          const isStudio = i === 0;
          return (
            <React.Fragment key={item.id}>
              <button
                onClick={() => {
                  onNavigate(item.id);
                  setMobileOpen(false);
                }}
                className={cx(
                  'group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm font-medium transition',
                  isActive
                    ? isStudio
                      ? 'bg-ai-50 text-ai-700'
                      : 'bg-brand-50 text-brand-700'
                    : 'text-zinc-600 hover:bg-zinc-100 hover:text-ink',
                )}
              >
                <Icon
                  className={cx(
                    'h-[18px] w-[18px] shrink-0',
                    isActive ? (isStudio ? 'text-ai-600' : 'text-brand-600') : 'text-zinc-400 group-hover:text-zinc-600',
                  )}
                />
                <span className="flex-1 truncate">{item.label}</span>
                {isStudio && !isActive && <Sparkles className="h-3.5 w-3.5 text-ai-400" />}
                {!!item.badge && (
                  <span className="min-w-5 rounded-full bg-amber-100 px-1.5 text-center text-xs font-semibold text-amber-800">
                    {item.badge}
                  </span>
                )}
              </button>
              {isStudio && <div className="my-2 mx-3 border-t border-zinc-100" />}
            </React.Fragment>
          );
        })}

        <div className="my-3 mx-3 border-t border-zinc-100" />
        <div className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
          Clinical Modules
        </div>
        <button
          type="button"
          onClick={() => {
            setMobileOpen(false);
            startGlobalProductTour(router, false);
          }}
          className="flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm font-medium text-brand-700 bg-brand-50/70 hover:bg-brand-100"
        >
          <PlayCircle className="h-[18px] w-[18px] text-brand-600" />
          <span>Guided Product Tour</span>
        </button>
        {modules?.map((m) => {
          const Icon = m.icon;
          const isActive = m.id === active;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => {
                onNavigate(m.id);
                setMobileOpen(false);
              }}
              className={cx(
                'flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm font-medium transition',
                isActive ? 'bg-brand-50 text-brand-700' : 'text-zinc-600 hover:bg-zinc-100 hover:text-ink',
              )}
            >
              <Icon className={cx('h-[18px] w-[18px] shrink-0', isActive ? 'text-brand-600' : 'text-zinc-500')} />
              <span className="truncate">{m.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-zinc-100 p-3">
        <div className="flex items-center gap-3 rounded-xl px-2 py-2">
          <span className="flex h-9 w-9 items-center justify-center rounded-full bg-brand-100 text-[13px] font-semibold text-brand-700">
            {meta.initials}
          </span>
          <div className="min-w-0 flex-1 leading-tight">
            <div className="truncate text-sm font-medium text-ink">{meta.person}</div>
            <div className="truncate text-xs text-zinc-500">{meta.detail}</div>
          </div>
          <Link href="/login" title="Switch role" className="rounded-lg p-2 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700">
            <LogOut className="h-4 w-4" />
          </Link>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen w-full">
      {/* Desktop sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 border-r border-zinc-200 bg-white">
        <div className="sticky top-0 h-screen">{sidebar}</div>
      </aside>

      {/* Mobile sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-zinc-900/30" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 bg-white shadow-pop animate-slide-up">
            <button onClick={() => setMobileOpen(false)} className="absolute right-3 top-4 rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-100">
              <X className="h-4 w-4" />
            </button>
            {sidebar}
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center gap-3 border-b border-zinc-200 bg-white/85 px-4 backdrop-blur sm:px-8">
          <button onClick={() => setMobileOpen(true)} className="rounded-lg p-2 text-zinc-500 hover:bg-zinc-100 lg:hidden" aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[15px] font-semibold text-ink">{activeItem?.label}</div>
            {activeItem?.hint && <div className="hidden truncate text-xs text-zinc-500 sm:block">{activeItem.hint}</div>}
          </div>
          {topRight}
        </header>
        <main className="flex-1 px-4 py-6 sm:px-8 sm:py-8">
          <div className="mx-auto w-full max-w-6xl animate-fade-in" key={active}>
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
