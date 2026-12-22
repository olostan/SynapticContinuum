import React from 'react';

export function Card({
  title,
  subtitle,
  right,
  children,
  className = '',
  preserveTitleCase = false,
}: {
  title?: string;
  subtitle?: string;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  preserveTitleCase?: boolean;
}) {
  return (
    <section
      className={`rounded-lg border border-[var(--border)] bg-[var(--bg-panel)] ${className}`}
    >
      {(title || right) && (
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-3.5 py-2">
          <div className="min-w-0">
            {title && (
              <h2
                className={`truncate text-[12px] font-semibold tracking-wide text-[var(--text-primary)] ${
                  preserveTitleCase ? 'font-mono' : 'uppercase'
                }`}
              >
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="truncate text-[11px] text-[var(--text-muted)]">{subtitle}</p>
            )}
          </div>
          {right && <div className="flex items-center gap-2 shrink-0">{right}</div>}
        </header>
      )}
      <div className="p-3.5">{children}</div>
    </section>
  );
}

export type BadgeTone =
  | 'observed'
  | 'imagined'
  | 'recalled'
  | 'organ'
  | 'error'
  | 'ok'
  | 'stale'
  | 'neutral';

const TONE_CLASS: Record<BadgeTone, string> = {
  observed: 'border-[var(--stream-observed)]/40 bg-[var(--stream-observed)]/12 text-[var(--stream-observed)]',
  imagined: 'border-[var(--stream-imagined)]/40 bg-[var(--stream-imagined)]/12 text-[var(--stream-imagined)]',
  recalled: 'border-[var(--stream-recalled)]/40 bg-[var(--stream-recalled)]/12 text-[var(--stream-recalled)]',
  organ: 'border-[var(--stream-organ)]/40 bg-[var(--stream-organ)]/12 text-[var(--stream-organ)]',
  error: 'border-[var(--stream-error)]/40 bg-[var(--stream-error)]/12 text-[var(--stream-error)]',
  ok: 'border-[var(--stream-ok)]/40 bg-[var(--stream-ok)]/12 text-[var(--stream-ok)]',
  stale: 'border-[var(--stream-stale)]/50 bg-[var(--stream-stale)]/15 text-[var(--text-muted)]',
  neutral: 'border-[var(--border-strong)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]',
};

export function Badge({
  children,
  tone = 'neutral',
  className = '',
  title,
}: {
  children: React.ReactNode;
  tone?: BadgeTone;
  className?: string;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap ${TONE_CLASS[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function MetricTile({
  label,
  value,
  unit,
  sub,
  tone,
  missingReason,
}: {
  label: string;
  value: string;
  unit?: string;
  sub?: string;
  tone?: 'observed' | 'imagined' | 'recalled' | 'organ' | 'error' | 'ok';
  missingReason?: string;
}) {
  const accentStyle = tone ? { color: `var(--stream-${tone})` } : undefined;
  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)]/55 px-3 py-2 min-w-0">
      <div className="truncate text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
        {label}
      </div>
      <div className="mt-0.5 flex items-baseline gap-1 min-w-0">
        <span
          className="font-mono text-[16px] font-semibold leading-tight text-[var(--text-primary)] tabular-nums truncate"
          style={accentStyle}
        >
          {value}
        </span>
        {unit && <span className="text-[10px] text-[var(--text-muted)] shrink-0">{unit}</span>}
      </div>
      {(sub || missingReason) && (
        <div className="mt-0.5 truncate text-[10px] text-[var(--text-muted)]" title={missingReason || sub}>
          {missingReason ? `missing: ${missingReason}` : sub}
        </div>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  detail,
}: {
  title: string;
  detail?: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-subtle)]/30 px-4 py-8 text-center">
      <div className="text-[12px] font-medium text-[var(--text-secondary)]">{title}</div>
      {detail && <p className="mt-1 max-w-md text-[11px] text-[var(--text-muted)]">{detail}</p>}
    </div>
  );
}

export function KVRow({
  k,
  v,
  mono = false,
}: {
  k: string;
  v: React.ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex items-start justify-between gap-3 border-b border-[var(--border)]/60 py-1 text-[11px] last:border-b-0">
      <span className="shrink-0 text-[var(--text-muted)]">{k}</span>
      <span className={`min-w-0 break-all text-right text-[var(--text-primary)] ${mono ? 'font-mono' : ''}`}>
        {v}
      </span>
    </div>
  );
}
