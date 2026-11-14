"use client";

import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { TrajectoryResponse } from "@/lib/types";
import { fmtWar, niceStep } from "@/lib/format";

export interface Series {
  trajectory: TrajectoryResponse;
  color: string;
  label: string;
}

interface Props {
  series: Series[];
  /** Draw the p10–p90 band (single-player view). */
  band?: boolean;
  height?: number;
}

const PL = 26;
const PR = 8;
const PT = 12;
const PB = 20;

/**
 * WAR by age: past actual (dim line + dots), projected mean (solid), optional
 * p10–p90 band, and a "today" divider. Several series share the age axis.
 */
export function TrajectoryChart({ series, band = series.length === 1, height = 180 }: Props) {
  // Draw in CSS pixels so text stays the same size at any container width.
  const boxRef = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(360);
  useLayoutEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.max(240, el.clientWidth - 16)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const [hoverAge, setHoverAge] = useState<number | null>(null);
  const H = height;

  const geom = useMemo(() => {
    const ages: number[] = [];
    let lo = 0;
    let hi = 1;
    for (const s of series) {
      for (const p of s.trajectory.past) {
        ages.push(p.age);
        lo = Math.min(lo, p.war);
        hi = Math.max(hi, p.war);
      }
      for (const p of s.trajectory.projected) {
        ages.push(p.age);
        lo = Math.min(lo, band ? p.p10 : p.mean);
        hi = Math.max(hi, band ? p.p90 : p.mean);
      }
    }
    const aMin = ages.length ? Math.min(...ages) : 20;
    const aMax = ages.length ? Math.max(...ages, aMin + 1) : 30;
    const step = niceStep(hi - lo, 4);
    const yMin = Math.floor(lo / step) * step;
    const yMax = Math.ceil((hi * 1.08) / step) * step;
    const x = (a: number) => PL + ((W - PL - PR) * (a - aMin)) / (aMax - aMin || 1);
    const y = (v: number) => H - PB - ((v - yMin) / (yMax - yMin || 1)) * (H - PT - PB);
    const yTicks: number[] = [];
    for (let v = yMin; v <= yMax + 1e-9; v += step) yTicks.push(Math.round(v * 100) / 100);
    const ageStep = aMax - aMin > 14 ? 4 : 2;
    const xTicks: number[] = [];
    for (let a = Math.ceil(aMin / ageStep) * ageStep; a <= aMax; a += ageStep) xTicks.push(a);
    return { aMin, aMax, x, y, yTicks, xTicks };
  }, [series, band, H, W]);

  const { x, y, yTicks, xTicks, aMin, aMax } = geom;
  const path = (pts: [number, number][]) => pts.map(([a, v], i) => `${i ? "L" : "M"}${x(a).toFixed(1)},${y(v).toFixed(1)}`).join("");

  // "today" is an age only for a single player; ages differ across a comparison.
  const first = series.length === 1 ? series[0].trajectory : undefined;
  const todayAge =
    first && first.projected.length ? first.projected[0].age - 0.5 : first?.past.length ? first.past.at(-1)!.age + 0.5 : null;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const a = Math.round(aMin + ((px - PL) / (W - PL - PR)) * (aMax - aMin));
    setHoverAge(Math.max(aMin, Math.min(aMax, a)));
  };

  const tip =
    hoverAge == null
      ? null
      : series
          .map((s) => {
            const past = s.trajectory.past.find((p) => p.age === hoverAge);
            const proj = s.trajectory.projected.find((p) => p.age === hoverAge);
            const prefix = series.length > 1 ? `${s.label.split(" ").at(-1)} ` : "";
            if (past) return `${prefix}${past.season} · ${fmtWar(past.war)} WAR`;
            if (proj)
              return band
                ? `${prefix}${proj.season} · ${fmtWar(proj.mean)} (${fmtWar(proj.p10)}–${fmtWar(proj.p90)})`
                : `${prefix}${fmtWar(proj.mean)}`;
            return null;
          })
          .filter(Boolean);

  return (
    <div className="chart" ref={boxRef}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`WAR by age, ${series.map((s) => s.label).join(", ")}: past actual and projected median${band ? " with 10th–90th percentile band" : ""}`}
        onPointerMove={onMove}
        onPointerLeave={() => setHoverAge(null)}
      >
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={PL} x2={W - PR} y1={y(v)} y2={y(v)} stroke="var(--border)" strokeWidth={v === 0 ? 1 : 0.5} />
            <text x={PL - 5} y={y(v) + 3} textAnchor="end" fontSize="9" fontFamily="var(--font-mono)" fill="var(--fg-mute)">
              {v}
            </text>
          </g>
        ))}
        {xTicks.map((a) => (
          <text key={a} x={x(a)} y={H - PB + 13} textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--fg-mute)">
            {a}
          </text>
        ))}
        {todayAge != null && todayAge > aMin && todayAge < aMax && (
          <g>
            <line x1={x(todayAge)} x2={x(todayAge)} y1={PT} y2={H - PB} stroke="var(--border-strong)" strokeDasharray="2,3" />
            <text x={x(todayAge) + 4} y={PT + 7} fontSize="9" fontFamily="var(--font-mono)" fill="var(--fg-mute)">
              today
            </text>
          </g>
        )}
        {series.map((s) => {
          const t = s.trajectory;
          const proj = t.projected;
          const lastPast = t.past.at(-1);
          // Connect the projection to the last actual season so the line reads continuously.
          const p50Pts: [number, number][] = [
            ...(lastPast && proj.length && proj[0].age - lastPast.age === 1 ? [[lastPast.age, lastPast.war] as [number, number]] : []),
            ...proj.map((p) => [p.age, p.mean] as [number, number]),
          ];
          const bandD =
            band && proj.length
              ? path(proj.map((p) => [p.age, p.p90])) +
                proj
                  .slice()
                  .reverse()
                  .map((p) => `L${x(p.age).toFixed(1)},${y(p.p10).toFixed(1)}`)
                  .join("") +
                "Z"
              : null;
          return (
            <g key={t.player_id}>
              {bandD && <path d={bandD} fill={s.color} opacity="0.18" />}
              {t.past.length > 0 && (
                <>
                  <path d={path(t.past.map((p) => [p.age, p.war]))} fill="none" stroke={series.length > 1 ? s.color : "var(--fg-dim)"} strokeWidth="1.5" opacity={series.length > 1 ? 0.55 : 1} />
                  {t.past.map((p) => (
                    <circle key={p.season} cx={x(p.age)} cy={y(p.war)} r="1.8" fill={series.length > 1 ? s.color : "var(--fg-dim)"} />
                  ))}
                </>
              )}
              {p50Pts.length > 0 && <path d={path(p50Pts)} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />}
            </g>
          );
        })}
        {hoverAge != null && (
          <line x1={x(hoverAge)} x2={x(hoverAge)} y1={PT} y2={H - PB} stroke="var(--fg-mute)" strokeWidth="0.75" />
        )}
      </svg>
      {tip && tip.length > 0 && (
        <div className="chart-tip">
          <div>age {hoverAge}</div>
          {tip.map((t, i) => (
            <div key={i}>{t}</div>
          ))}
        </div>
      )}
    </div>
  );
}
