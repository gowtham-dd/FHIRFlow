'use client';

import React from 'react';
import { X, Loader2 } from 'lucide-react';

export function cx(...parts: Array<string | false | null | undefined>) {
  return parts.filter(Boolean).join(' ');
}

/* ── Card ─────────────────────────────────────────────────────────────── */
export function Card({
  children,
  className,
  padded = true,
}: {
  children: React.ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <div className={cx('rounded-2xl border border-zinc-200 bg-white shadow-card', padded && 'p-5 sm:p-6', className)}>
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  subtitle,
  icon: Icon,
  action,
}: {
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  icon?: React.ElementType;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-4 mb-4">
      <div className="flex items-start gap-3 min-w-0">
        {Icon && (
          <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-brand-50 text-brand-600">
            <Icon className="h-[18px] w-[18px]" />
          </span>
        )}
        <div className="min-w-0">
          <h3 className="text-[15px] font-semibold text-ink leading-snug">{title}</h3>
          {subtitle && <p className="text-[13px] text-zinc-500 mt-0.5">{subtitle}</p>}
        </div>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

/* ── Page header ──────────────────────────────────────────────────────── */
export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between mb-6">
      <div>
        <h1 className="text-[22px] font-semibold tracking-tight text-ink">{title}</h1>
        {subtitle && <p className="text-sm text-zinc-500 mt-1 max-w-2xl">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

/* ── Button ───────────────────────────────────────────────────────────── */
type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'ai' | 'success';

const BUTTON_STYLES: Record<ButtonVariant, string> = {
  primary: 'bg-brand-600 text-white hover:bg-brand-700 shadow-sm',
  secondary: 'bg-white text-zinc-700 border border-zinc-200 hover:bg-zinc-50 hover:border-zinc-300',
  ghost: 'text-zinc-600 hover:bg-zinc-100 hover:text-ink',
  danger: 'bg-white text-rose-700 border border-rose-200 hover:bg-rose-50',
  ai: 'bg-ai-600 text-white hover:bg-ai-700 shadow-sm',
  success: 'bg-emerald-600 text-white hover:bg-emerald-700 shadow-sm',
};

export function Button({
  variant = 'primary',
  size = 'md',
  loading,
  icon: Icon,
  className,
  children,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  size?: 'sm' | 'md' | 'lg';
  loading?: boolean;
  icon?: React.ElementType;
}) {
  const sizes = {
    sm: 'h-8 px-3 text-[13px] gap-1.5 rounded-lg',
    md: 'h-10 px-4 text-sm gap-2 rounded-xl',
    lg: 'h-12 px-5 text-[15px] gap-2 rounded-xl',
  };
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        'inline-flex items-center justify-center font-medium transition active:scale-[0.98] disabled:opacity-50 disabled:pointer-events-none whitespace-nowrap',
        sizes[size],
        BUTTON_STYLES[variant],
        className,
      )}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : Icon ? <Icon className="h-4 w-4" /> : null}
      {children}
    </button>
  );
}

/* ── Badge ────────────────────────────────────────────────────────────── */
export type Tone = 'neutral' | 'brand' | 'success' | 'warning' | 'danger' | 'info' | 'ai';

const TONES: Record<Tone, string> = {
  neutral: 'bg-zinc-100 text-zinc-700 ring-zinc-200',
  brand: 'bg-brand-50 text-brand-700 ring-brand-200',
  success: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  warning: 'bg-amber-50 text-amber-800 ring-amber-200',
  danger: 'bg-rose-50 text-rose-700 ring-rose-200',
  info: 'bg-sky-50 text-sky-700 ring-sky-200',
  ai: 'bg-ai-50 text-ai-700 ring-ai-200',
};

export function Badge({ tone = 'neutral', children, dot, className }: { tone?: Tone; children: React.ReactNode; dot?: boolean; className?: string }) {
  return (
    <span className={cx('inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset', TONES[tone], className)}>
      {dot && <span className="h-1.5 w-1.5 rounded-full bg-current" />}
      {children}
    </span>
  );
}

/** Map any backend status string to a tone. */
export function statusTone(status?: string | null): Tone {
  const s = (status || '').toUpperCase();
  if (/(APPROVED|COMPLETED|VERIFIED|READY|RESOLVED|AVAILABLE|CLEARED|RESERVED|SCHEDULED|PASS)/.test(s)) return 'success';
  if (/(REJECTED|FAILED|ERROR|EMERGENCY|DECLINED|IN_SURGERY|IN_OPERATION)/.test(s)) return 'danger';
  if (/(PENDING|REQUIRED|WAITING|OPEN|URGENT|BLOCKED|QUEUED|UNRESERVED|ESCALATED|RINGING)/.test(s)) return 'warning';
  if (/(REGULAR|ON_CALL|PROCESSING|RUNNING|CONNECTED)/.test(s)) return 'info';
  return 'neutral';
}

export function StatusBadge({ status }: { status?: string | null }) {
  const label = (status || 'UNKNOWN').replace(/_/g, ' ').toLowerCase();
  return (
    <Badge tone={statusTone(status)} dot>
      <span className="capitalize">{label}</span>
    </Badge>
  );
}

/* ── Stat ─────────────────────────────────────────────────────────────── */
export function Stat({
  label,
  value,
  hint,
  icon: Icon,
  tone = 'brand',
  progress,
  onClick,
}: {
  label: string;
  value: React.ReactNode;
  hint?: React.ReactNode;
  icon?: React.ElementType;
  tone?: 'brand' | 'ai' | 'warning' | 'success' | 'danger';
  progress?: number;
  onClick?: () => void;
}) {
  const iconTone = {
    brand: 'bg-brand-50 text-brand-600',
    ai: 'bg-ai-50 text-ai-600',
    warning: 'bg-amber-50 text-amber-600',
    success: 'bg-emerald-50 text-emerald-600',
    danger: 'bg-rose-50 text-rose-600',
  }[tone];
  const barTone = {
    brand: 'bg-brand-500',
    ai: 'bg-ai-500',
    warning: 'bg-amber-500',
    success: 'bg-emerald-500',
    danger: 'bg-rose-500',
  }[tone];
  const Wrapper: React.ElementType = onClick ? 'button' : 'div';
  return (
    <Wrapper
      onClick={onClick}
      className={cx(
        'text-left w-full rounded-2xl border border-zinc-200 bg-white p-5 shadow-card',
        onClick && 'transition hover:border-brand-300 hover:shadow-pop',
      )}
    >
      <div className="flex items-center justify-between">
        <span className="text-[13px] font-medium text-zinc-500">{label}</span>
        {Icon && (
          <span className={cx('flex h-8 w-8 items-center justify-center rounded-lg', iconTone)}>
            <Icon className="h-4 w-4" />
          </span>
        )}
      </div>
      <div className="mt-2 text-[28px] font-semibold tracking-tight text-ink leading-none">{value}</div>
      {hint && <div className="mt-2 text-[13px] text-zinc-500">{hint}</div>}
      {progress !== undefined && (
        <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-zinc-100">
          <div className={cx('h-full rounded-full transition-all duration-500', barTone)} style={{ width: `${Math.max(0, Math.min(100, progress))}%` }} />
        </div>
      )}
    </Wrapper>
  );
}

/* ── Empty state ──────────────────────────────────────────────────────── */
export function EmptyState({ icon: Icon, title, hint }: { icon?: React.ElementType; title: string; hint?: string }) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-10 px-4">
      {Icon && (
        <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-zinc-100 text-zinc-400 mb-3">
          <Icon className="h-5 w-5" />
        </span>
      )}
      <p className="text-sm font-medium text-zinc-700">{title}</p>
      {hint && <p className="text-[13px] text-zinc-500 mt-1 max-w-sm">{hint}</p>}
    </div>
  );
}

/* ── Form fields ──────────────────────────────────────────────────────── */
export const inputClass =
  'w-full rounded-xl border border-zinc-200 bg-white px-3.5 py-2.5 text-sm text-ink placeholder:text-zinc-400 shadow-sm transition focus:border-brand-400 focus:outline-none focus:ring-4 focus:ring-brand-100';

export function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="block text-[13px] font-medium text-zinc-700 mb-1.5">{label}</span>
      {children}
      {hint && <span className="block text-xs text-zinc-500 mt-1">{hint}</span>}
    </label>
  );
}

/* ── Modal ────────────────────────────────────────────────────────────── */
export function Modal({
  open,
  onClose,
  title,
  subtitle,
  children,
  footer,
  size = 'md',
}: {
  open: boolean;
  onClose: () => void;
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  children: React.ReactNode;
  footer?: React.ReactNode;
  size?: 'sm' | 'md' | 'lg';
}) {
  if (!open) return null;
  const widths = { sm: 'max-w-md', md: 'max-w-lg', lg: 'max-w-3xl' };
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-900/40 backdrop-blur-[2px] p-4 animate-fade-in" onClick={onClose}>
      <div
        className={cx('w-full rounded-2xl bg-white shadow-pop border border-zinc-200 max-h-[88vh] flex flex-col animate-slide-up', widths[size])}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 px-6 pt-5 pb-4 border-b border-zinc-100">
          <div>
            <h3 className="text-base font-semibold text-ink">{title}</h3>
            {subtitle && <p className="text-[13px] text-zinc-500 mt-0.5">{subtitle}</p>}
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="px-6 py-5 overflow-y-auto">{children}</div>
        {footer && <div className="px-6 py-4 border-t border-zinc-100 flex justify-end gap-2">{footer}</div>}
      </div>
    </div>
  );
}

/* ── Segmented tabs ───────────────────────────────────────────────────── */
export function Tabs<T extends string>({
  value,
  onChange,
  items,
}: {
  value: T;
  onChange: (v: T) => void;
  items: Array<{ value: T; label: string; icon?: React.ElementType }>;
}) {
  return (
    <div className="inline-flex flex-wrap gap-1 rounded-xl bg-zinc-100 p-1">
      {items.map((it) => {
        const Icon = it.icon;
        const active = it.value === value;
        return (
          <button
            key={it.value}
            onClick={() => onChange(it.value)}
            className={cx(
              'inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-medium transition',
              active ? 'bg-white text-ink shadow-sm' : 'text-zinc-500 hover:text-ink',
            )}
          >
            {Icon && <Icon className="h-3.5 w-3.5" />}
            {it.label}
          </button>
        );
      })}
    </div>
  );
}
