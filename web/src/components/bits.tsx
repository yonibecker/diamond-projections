"use client";

import { useState } from "react";
import type { Band, Status } from "@/lib/types";
import { STATUS_LABEL } from "@/lib/labels";
import { fmtWar, initials } from "@/lib/format";

/* Headshots and logos load from MLB's image CDN (plain <img>: no Next image
   proxy needed, and a failed load falls back to initials / text). */

/** Player headshot, or initials when there is no photo or it fails to load. */
export function Avatar({ src, name, className }: { src: string | null; name: string; className: string }) {
  const [failed, setFailed] = useState<string | null>(null);
  const show = src && failed !== src;
  return (
    <div className={`${className}${show ? " has-img" : ""}`} aria-hidden="true">
      {initials(name)}
      {show && (
        // Covers the initials once loaded; they show while it loads.
        // eslint-disable-next-line @next/next/no-img-element
        <img src={src} alt="" loading="lazy" decoding="async" onError={() => setFailed(src)} />
      )}
    </div>
  );
}

/** Org abbreviation with its team logo ("FA" for free agents). */
export function OrgLabel({ org, logo }: { org: string | null; logo: string | null }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="org-label">
      {logo && !failed && (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={logo} alt="" width={14} height={14} loading="lazy" onError={() => setFailed(true)} />
      )}
      {org ?? "FA"}
    </span>
  );
}

export function StatusChip({ status }: { status: Status }) {
  return <span className={`status ${status}`}>{STATUS_LABEL[status]}</span>;
}

/** p10–p90 band with a tick at the mean (the headline value), on a shared [min, max] axis. */
export function BandBar({ band, min = 0, max, width = 110 }: { band: Band; min?: number; max: number; width?: number }) {
  const h = 14;
  const x = (v: number) => Math.max(0, Math.min(width, ((v - min) / (max - min || 1)) * width));
  const x1 = x(band.p10);
  const x5 = x(band.mean);
  const x9 = x(band.p90);
  return (
    <svg viewBox={`0 0 ${width} ${h}`} width={width} height={h} aria-hidden="true">
      <rect x="0" y="6" width={width} height="2" fill="var(--bg-elev-2)" rx="1" />
      <rect x={x1} y="5" width={Math.max(2, x9 - x1)} height="4" fill="var(--accent-dim)" rx="2" />
      <rect x={Math.max(0, x5 - 1)} y="2" width="2" height="10" fill="var(--accent)" />
    </svg>
  );
}

export function BandText({ band, digits = 0 }: { band: Band; digits?: number }) {
  return (
    <>
      {fmtWar(band.p10, digits)}–{fmtWar(band.p90, digits)}
    </>
  );
}

export const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

/**
 * A number field that can be cleared while typing: the parent only hears
 * valid numbers (clamped to min/max), and the field shows the last valid
 * value again when it loses focus.
 */
export function NumberInput({
  value,
  onValue,
  min,
  max,
  ...rest
}: Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type" | "min" | "max"> & {
  value: number;
  onValue: (n: number) => void;
  min?: number;
  max?: number;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <input
      {...rest}
      type="number"
      inputMode="decimal"
      min={min}
      max={max}
      value={draft ?? String(value)}
      onChange={(e) => {
        const t = e.target.value;
        setDraft(t);
        const n = Number(t);
        if (t.trim() === "" || !Number.isFinite(n)) return;
        onValue(Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n)));
      }}
      onBlur={(e) => {
        setDraft(null);
        rest.onBlur?.(e);
      }}
    />
  );
}
