'use client';

import React, { useCallback, useEffect, useState } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import {
  ChevronLeft,
  ChevronRight,
  MousePointer2,
  Pause,
  Play,
  Sparkles,
  X,
} from 'lucide-react';
import { loginDemoUser } from '@/lib/auth';

const TOUR_ACTIVE_KEY = 'fhirflow_tour_active';
const TOUR_STEP_KEY = 'fhirflow_tour_step';
const TOUR_AUTO_KEY = 'fhirflow_tour_autoplay';

export interface ProductTourStep {
  route: string;
  userId: string;
  roleLabel: string;
  selector: string;
  title: string;
  what: string;
  actionHint: string;
}

export const PRODUCT_TOUR_STEPS: ProductTourStep[] = [
  {
    route: '/admin?section=opd_queue',
    userId: 'admin001',
    roleLabel: '1/6 · Admin OPD Desk',
    selector: '[data-tour="opd-checkin"], form',
    title: 'Check-In a Walk-In or Booked Patient',
    what: 'Register a patient on the live OPD board inside the Admin portal. The system estimates exact waiting minutes and sends an SMS/WhatsApp alert immediately.',
    actionHint: 'Click "Issue Token & Send WhatsApp Alert" or switch between WALK_IN / BOOKED.',
  },
  {
    route: '/admin?section=opd_queue',
    userId: 'admin001',
    roleLabel: '2/6 · OPD Rebalancing',
    selector: '[data-tour="opd-delay"]',
    title: 'Report Doctor Delay & Rebalance Queue',
    what: 'When a doctor runs >15 mins late, clicking +25m Delay creates a staff-approved rebalance option to move walk-ins to an available peer doctor.',
    actionHint: 'Click "+25m Delay" on doc001 to reduce patient wait times.',
  },
  {
    route: '/doctor?section=rx',
    userId: 'doc001',
    roleLabel: '3/6 · Doctor Workspace',
    selector: '[data-tour="rx-tester"], main',
    title: 'Doctor Cockpit: Write & Check Prescriptions',
    what: 'Dr. Sarah Jenkins reviews patient allergies, writes digital prescriptions with safety checks, and confirms any unclear prescription details.',
    actionHint: 'Use the left sidebar tabs or write a prescription for the current patient.',
  },
  {
    route: '/patient?section=rx',
    userId: 'pat001',
    roleLabel: '4/6 · Patient Care Portal',
    selector: '[data-tour="patient-rx-upload"], main',
    title: 'Patient View: Upload Prescription & Safety Check',
    what: 'Patients upload a handwritten prescription photo for live scanning, view extracted medicines & food timings, and track their OPD wait time.',
    actionHint: 'Upload a prescription photo here or switch to My OPD Wait Time in the sidebar.',
  },
  {
    route: '/admin?section=medicines',
    userId: 'admin001',
    roleLabel: '5/6 · Admin Medicine Catalogue',
    selector: 'main, form',
    title: 'Admin Medicine Catalogue & Verification',
    what: 'Hospital Admins add new medicines to the verified formulary, verify pending entries, and oversee prescription safety reviews.',
    actionHint: 'Add a medicine or review pending prescriptions right inside the Admin sidebar.',
  },
  {
    route: '/admin?section=studio',
    userId: 'admin001',
    roleLabel: '6/6 · Hospital Admin & Quick Command',
    selector: '[data-tour="code-mode-toggle"], main',
    title: 'Admin Command Center & Quick Command',
    what: 'Hospital Admins monitor bed/OT capacity, approve requests, and run hospital-wide queries directly from the Hospital Assistant.',
    actionHint: 'Ask the Hospital Assistant for a capacity, OPD, or prescription briefing.',
  },
];

export function startGlobalProductTour(router: ReturnType<typeof useRouter>, autoPlay = true) {
  if (typeof window === 'undefined') return;
  localStorage.setItem(TOUR_ACTIVE_KEY, '1');
  localStorage.setItem(TOUR_STEP_KEY, '0');
  localStorage.setItem(TOUR_AUTO_KEY, autoPlay ? '1' : '0');
  window.dispatchEvent(new Event('fhirflow-tour-start'));
  loginDemoUser(PRODUCT_TOUR_STEPS[0].userId, 'demo')
    .catch(() => undefined)
    .finally(() => {
      router.push(PRODUCT_TOUR_STEPS[0].route);
    });
}

export default function GuidedTourOverlay() {
  const pathname = usePathname();
  const router = useRouter();
  const [active, setActive] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [autoPlay, setAutoPlay] = useState(false);
  const [targetRect, setTargetRect] = useState<{ top: number; left: number; width: number; height: number } | null>(null);

  const syncFromStorage = useCallback(() => {
    if (typeof window === 'undefined') return;
    const isOn = localStorage.getItem(TOUR_ACTIVE_KEY) === '1';
    const idx = Math.max(0, Math.min(PRODUCT_TOUR_STEPS.length - 1, Number(localStorage.getItem(TOUR_STEP_KEY) || '0')));
    const auto = localStorage.getItem(TOUR_AUTO_KEY) === '1';
    setActive(isOn);
    setStepIdx(idx);
    setAutoPlay(auto);
  }, []);

  useEffect(() => {
    syncFromStorage();
    window.addEventListener('fhirflow-tour-start', syncFromStorage);
    return () => window.removeEventListener('fhirflow-tour-start', syncFromStorage);
  }, [syncFromStorage]);

  const step = PRODUCT_TOUR_STEPS[stepIdx];

  // Ensure we are on the step's route (including ?section=...) and locate the real DOM target ONLY after it mounts
  useEffect(() => {
    setTargetRect(null);
    if (!active || !step) return;
    const currentFull = typeof window !== 'undefined' ? `${pathname}${window.location.search}` : pathname;
    if (currentFull !== step.route) {
      loginDemoUser(step.userId, 'demo')
        .catch(() => undefined)
        .finally(() => {
          router.push(step.route);
          const sec = step.route.split('section=')[1];
          if (sec) window.dispatchEvent(new CustomEvent('fhirflow-tour-section', { detail: sec }));
        });
      return;
    }

    let cancelled = false;
    let obs: MutationObserver | null = null;
    let rObs: ResizeObserver | null = null;

    const locate = () => {
      if (cancelled) return false;
      const selectors = step.selector.split(',').map((s) => s.trim());
      let el: Element | null = null;
      for (const sel of selectors) {
        const candidate = document.querySelector(sel);
        if (candidate) {
          const r = candidate.getBoundingClientRect();
          if (r.width > 20 && r.height > 20) {
            el = candidate;
            break;
          }
        }
      }
      if (!el) return false;

      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return false;

      setTargetRect({
        top: Math.max(8, rect.top),
        left: Math.max(8, rect.left),
        width: Math.min(window.innerWidth - 16, rect.width),
        height: Math.min(window.innerHeight - 16, rect.height),
      });

      if (!rObs) {
        rObs = new ResizeObserver(() => {
          const r2 = el!.getBoundingClientRect();
          if (r2.width > 0 && r2.height > 0) {
            setTargetRect({
              top: Math.max(8, r2.top),
              left: Math.max(8, r2.left),
              width: Math.min(window.innerWidth - 16, r2.width),
              height: Math.min(window.innerHeight - 16, r2.height),
            });
          }
        });
        rObs.observe(el);
      }
      return true;
    };

    const t1 = setTimeout(() => {
      if (!locate()) {
        obs = new MutationObserver(() => {
          if (locate()) {
            obs?.disconnect();
          }
        });
        obs.observe(document.body, { childList: true, subtree: true });
      }
    }, 450);

    const t2 = setTimeout(locate, 1100);
    window.addEventListener('resize', locate);
    window.addEventListener('scroll', locate, true);

    return () => {
      cancelled = true;
      clearTimeout(t1);
      clearTimeout(t2);
      obs?.disconnect();
      rObs?.disconnect();
      window.removeEventListener('resize', locate);
      window.removeEventListener('scroll', locate, true);
    };
  }, [active, step, pathname, router]);

  const goToStep = useCallback(
    async (nextIdx: number) => {
      const clamped = Math.max(0, Math.min(PRODUCT_TOUR_STEPS.length - 1, nextIdx));
      localStorage.setItem(TOUR_STEP_KEY, String(clamped));
      setStepIdx(clamped);
      const nextStep = PRODUCT_TOUR_STEPS[clamped];
      await loginDemoUser(nextStep.userId, 'demo').catch(() => undefined);
      const currentFull = typeof window !== 'undefined' ? `${pathname}${window.location.search}` : pathname;
      if (currentFull !== nextStep.route) {
        router.push(nextStep.route);
        const sec = nextStep.route.split('section=')[1];
        if (sec) window.dispatchEvent(new CustomEvent('fhirflow-tour-section', { detail: sec }));
      }
    },
    [pathname, router],
  );

  useEffect(() => {
    if (!active || !autoPlay) return;
    const timer = setTimeout(() => {
      if (stepIdx < PRODUCT_TOUR_STEPS.length - 1) {
        goToStep(stepIdx + 1);
      } else {
        setAutoPlay(false);
        localStorage.setItem(TOUR_AUTO_KEY, '0');
      }
    }, 5500);
    return () => clearTimeout(timer);
  }, [active, autoPlay, stepIdx, goToStep]);

  const stopTour = () => {
    localStorage.removeItem(TOUR_ACTIVE_KEY);
    localStorage.removeItem(TOUR_STEP_KEY);
    localStorage.removeItem(TOUR_AUTO_KEY);
    setActive(false);
    setAutoPlay(false);
  };

  if (!active || !step) return null;

  const showSpotlight = pathname === step.route && targetRect !== null;
  const cursorX = targetRect ? targetRect.left + Math.min(targetRect.width * 0.5, 160) : 220;
  const cursorY = targetRect ? targetRect.top + Math.min(targetRect.height * 0.35, 90) : 180;

  return (
    <>
      {/* Spotlight Highlight Ring around the real UI element (only after screen renders) */}
      {showSpotlight && (
        <div
          className="pointer-events-none fixed z-[90] rounded-2xl border-2 border-brand-500 ring-4 ring-brand-400/35 transition-all duration-500"
          style={{
            top: targetRect.top - 4,
            left: targetRect.left - 4,
            width: targetRect.width + 8,
            height: targetRect.height + 8,
          }}
        />
      )}

      {/* Animated Claude-in-Chrome Style Virtual Cursor */}
      {showSpotlight && (
        <div
          className="pointer-events-none fixed z-[95] transition-all duration-700 ease-out"
          style={{ transform: `translate(${cursorX}px, ${cursorY}px)` }}
        >
          <div className="relative flex items-center gap-1.5">
            <span className="absolute -left-2 -top-2 h-9 w-9 animate-ping rounded-full bg-brand-400/40" />
            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-brand-600 text-white shadow-lg ring-4 ring-white">
              <MousePointer2 className="h-4 w-4" />
            </span>
            <span className="rounded-full bg-zinc-900 px-2.5 py-0.5 text-[11px] font-semibold text-white shadow">
              {step.route}
            </span>
          </div>
        </div>
      )}

      {/* Floating Tour Coach Card */}
      <div className="fixed bottom-5 right-5 z-[100] w-[360px] max-w-[calc(100vw-2rem)] rounded-2xl border border-zinc-200 bg-white p-4 shadow-2xl">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-brand-50 px-2.5 py-0.5 text-[11px] font-semibold text-brand-700">
            <Sparkles className="h-3 w-3" /> {step.roleLabel}
          </span>
          <button onClick={stopTour} className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700" title="Exit tour">
            <X className="h-4 w-4" />
          </button>
        </div>

        <h3 className="mt-2 text-sm font-semibold text-zinc-900">{step.title}</h3>
        <p className="mt-1 text-xs leading-relaxed text-zinc-600">{step.what}</p>
        <div className="mt-2 rounded-lg bg-emerald-50 px-2.5 py-1.5 text-[11px] text-emerald-900">
          <strong>Try it:</strong> {step.actionHint}
        </div>

        <div className="mt-3 flex items-center justify-between gap-2">
          <button
            onClick={() => {
              const next = !autoPlay;
              setAutoPlay(next);
              localStorage.setItem(TOUR_AUTO_KEY, next ? '1' : '0');
            }}
            className="inline-flex items-center gap-1 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-brand-700"
          >
            {autoPlay ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {autoPlay ? 'Pause' : 'Auto-Play'}
          </button>

          <div className="flex items-center gap-1">
            <button
              onClick={() => goToStep(stepIdx - 1)}
              disabled={stepIdx === 0}
              className="rounded-lg border px-2 py-1 text-xs text-zinc-700 hover:bg-zinc-100 disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              onClick={() => {
                if (stepIdx < PRODUCT_TOUR_STEPS.length - 1) {
                  goToStep(stepIdx + 1);
                } else {
                  stopTour();
                }
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-zinc-800"
            >
              {stepIdx < PRODUCT_TOUR_STEPS.length - 1 ? 'Next' : 'Finish'} <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </>
  );
}

