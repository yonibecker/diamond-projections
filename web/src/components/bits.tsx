import type { Band, Status } from "@/lib/types";
import { STATUS_LABEL } from "@/lib/labels";
import { fmtWar } from "@/lib/format";

export function StatusChip({ status }: { status: Status }) {
  return <span className={`status ${status}`}>{STATUS_LABEL[status]}</span>;
}

/** p10–p90 band with a p50 tick, on a shared [min, max] axis. */
export function BandBar({ band, min = 0, max, width = 110 }: { band: Band; min?: number; max: number; width?: number }) {
  const h = 14;
  const x = (v: number) => Math.max(0, Math.min(width, ((v - min) / (max - min || 1)) * width));
  const x1 = x(band.p10);
  const x5 = x(band.p50);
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
