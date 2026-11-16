"use client";

import { useEffect, useRef, useState } from "react";
import type { FiltersResponse, Option, RankingsQuery, SortKey, SortOrder } from "@/lib/types";
import { AGE_PRESETS, CONTRACT_LABEL, SERVICE_PRESETS, SORT_LABEL, STATUS_LABEL } from "@/lib/labels";
import { activeFilterCount, SORTS } from "@/lib/query";
import { fold } from "@/lib/format";

export type FilterKey = "position" | "age" | "org" | "service" | "contract" | "status";
export const FILTER_ORDER: FilterKey[] = ["position", "age", "org", "service", "contract", "status"];

interface Props {
  query: RankingsQuery;
  options: FiltersResponse | undefined;
  onChange(patch: Partial<RankingsQuery>): void;
  onClear(): void;
  sort: SortKey;
  order: SortOrder;
  onSort(key: SortKey): void;
  total: number | null;
  /** Download the current view as CSV (omit to hide the button). */
  onExport?: () => void;
  exporting?: boolean;
  open: FilterKey | null;
  setOpen(k: FilterKey | null): void;
}

type Preset = { label: string; min: number | undefined; max: number | undefined };
/** Preset label if the bounds match one, else "lo–hi". */
function range(lo: number | undefined, hi: number | undefined, presets: readonly Preset[], unit = "") {
  const p = presets.find((x) => x.min === lo && x.max === hi);
  if (p) return p.label;
  return lo !== undefined && hi !== undefined ? `${lo}–${hi}${unit}` : lo !== undefined ? `${lo}+${unit}` : `≤ ${hi}${unit}`;
}

function summarize(list: string[] | undefined, labels?: Record<string, string>, max = 2) {
  if (!list?.length) return null;
  const names = list.map((v) => labels?.[v] ?? v);
  return names.length <= max ? names.join(", ") : `${names.slice(0, max).join(", ")} +${names.length - max}`;
}

function toggle<T>(list: T[] | undefined, v: T): T[] | undefined {
  const cur = list ?? [];
  const next = cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v];
  return next.length ? next : undefined;
}

function CheckList<T extends string>({
  options,
  selected,
  onToggle,
  pills,
}: {
  options: Option<T>[];
  selected: T[] | undefined;
  onToggle(v: T): void;
  pills?: boolean;
}) {
  return (
    <div className={`opts${pills ? "" : " col"}`} role="group">
      {options.map((o) => {
        const checked = selected?.includes(o.value) ?? false;
        return (
          <label key={o.value} className={`opt${checked ? " checked" : ""}`}>
            <input type="checkbox" checked={checked} onChange={() => onToggle(o.value)} />
            {o.label}
            {!pills && <span className="count">{o.count}</span>}
          </label>
        );
      })}
    </div>
  );
}

function NumRange({
  lo,
  hi,
  step,
  onCommit,
  label,
}: {
  lo: number | undefined;
  hi: number | undefined;
  step: number;
  label: string;
  onCommit(lo: number | undefined, hi: number | undefined): void;
}) {
  const parse = (s: string) => (s.trim() === "" || !Number.isFinite(Number(s)) ? undefined : Number(s));
  return (
    <div className="row">
      <input
        className="num-input"
        type="number"
        inputMode="decimal"
        step={step}
        aria-label={`${label} minimum`}
        placeholder="min"
        defaultValue={lo ?? ""}
        onBlur={(e) => onCommit(parse(e.target.value), hi)}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      />
      <span className="mute">to</span>
      <input
        className="num-input"
        type="number"
        inputMode="decimal"
        step={step}
        aria-label={`${label} maximum`}
        placeholder="max"
        defaultValue={hi ?? ""}
        onBlur={(e) => onCommit(lo, parse(e.target.value))}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      />
    </div>
  );
}

export function FilterBar({
  query,
  options,
  onChange,
  onClear,
  sort,
  order,
  onSort,
  total,
  open,
  setOpen,
  onExport,
  exporting,
}: Props) {
  const barRef = useRef<HTMLDivElement>(null);
  const [orgText, setOrgText] = useState("");

  // Close on outside click / Escape; focus the first control when opened.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!barRef.current?.querySelector(".popover")?.contains(e.target as Node) &&
          !(e.target as HTMLElement).closest(`[data-filter="${open}"]`)) setOpen(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setOpen(null);
        (barRef.current?.querySelector(`[data-filter="${open}"]`) as HTMLElement | null)?.focus();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey, true);
    const first = barRef.current?.querySelector(".popover input, .popover button") as HTMLElement | null;
    first?.focus();
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey, true);
    };
  }, [open, setOpen]);

  const statusLabels = STATUS_LABEL as Record<string, string>;
  const contractLabels = CONTRACT_LABEL as Record<string, string>;
  const chips: Record<FilterKey, { label: string; on: boolean }> = {
    position: {
      label: summarize(query.position) ? `Pos: ${summarize(query.position, undefined, 3)}` : "Position",
      on: !!query.position?.length,
    },
    age: {
      label: query.age_min !== undefined || query.age_max !== undefined ? `Age ${range(query.age_min, query.age_max, AGE_PRESETS)}` : "Age",
      on: query.age_min !== undefined || query.age_max !== undefined,
    },
    org: { label: summarize(query.org) ?? "Org", on: !!query.org?.length },
    service: {
      label:
        query.service_min !== undefined || query.service_max !== undefined
          ? `Service ${range(query.service_min, query.service_max, SERVICE_PRESETS, "y")}`
          : "Service time",
      on: query.service_min !== undefined || query.service_max !== undefined,
    },
    contract: { label: summarize(query.contract, contractLabels) ?? "Contract", on: !!query.contract?.length },
    status: { label: `Status: ${summarize(query.status, statusLabels, 3) ?? "all"}`, on: !!query.status?.length },
  };

  const hitters = options?.positions.filter((p) => p.player_type === "hitter") ?? [];
  const pitchers = options?.positions.filter((p) => p.player_type === "pitcher") ?? [];
  const orgs = (options?.orgs ?? []).filter(
    (o) => !orgText || fold(o.label).includes(fold(orgText)) || fold(o.value).includes(fold(orgText)),
  );
  const nActive = activeFilterCount(query);

  const popover = (k: FilterKey) => {
    switch (k) {
      case "position":
        return (
          <>
            <h4>Hitters</h4>
            <CheckList pills options={hitters} selected={query.position} onToggle={(v) => onChange({ position: toggle(query.position, v) })} />
            <h4>Pitchers</h4>
            <CheckList pills options={pitchers} selected={query.position} onToggle={(v) => onChange({ position: toggle(query.position, v) })} />
            <div className="foot">
              <button onClick={() => onChange({ position: hitters.map((h) => h.value) })}>All hitters</button>
              <button onClick={() => onChange({ position: pitchers.map((h) => h.value) })}>All pitchers</button>
              <button onClick={() => onChange({ position: undefined })}>Clear</button>
            </div>
          </>
        );
      case "age":
        return (
          <>
            <h4>Age at {options ? "as-of date" : "…"}</h4>
            <NumRange
              key={`${query.age_min}-${query.age_max}`}
              label="Age"
              lo={query.age_min}
              hi={query.age_max}
              step={0.5}
              onCommit={(lo, hi) => onChange({ age_min: lo, age_max: hi })}
            />
            <div className="opts">
              {AGE_PRESETS.map((p) => (
                <button
                  key={p.label}
                  className={`opt${query.age_min === p.min && query.age_max === p.max ? " checked" : ""}`}
                  onClick={() => onChange({ age_min: p.min, age_max: p.max })}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="foot">
              <span />
              <button onClick={() => onChange({ age_min: undefined, age_max: undefined })}>Clear</button>
            </div>
          </>
        );
      case "org":
        return (
          <>
            <input className="text-input" placeholder="Filter orgs…" aria-label="Filter orgs" value={orgText} onChange={(e) => setOrgText(e.target.value)} />
            <CheckList options={orgs} selected={query.org} onToggle={(v) => onChange({ org: toggle(query.org, v) })} />
            <div className="foot">
              <span />
              <button onClick={() => onChange({ org: undefined })}>Clear</button>
            </div>
          </>
        );
      case "service":
        return (
          <>
            <h4>MLB service years</h4>
            <div className="opts col">
              {SERVICE_PRESETS.map((p) => {
                const on = query.service_min === p.min && query.service_max === p.max;
                return (
                  <label key={p.label} className={`opt${on ? " checked" : ""}`}>
                    <input
                      type="radio"
                      name="svc"
                      checked={on}
                      onChange={() => onChange({ service_min: p.min, service_max: p.max })}
                    />
                    {p.label}
                  </label>
                );
              })}
            </div>
            <h4>Custom</h4>
            <NumRange
              key={`${query.service_min}-${query.service_max}`}
              label="Service time"
              lo={query.service_min}
              hi={query.service_max}
              step={0.1}
              onCommit={(lo, hi) => onChange({ service_min: lo, service_max: hi })}
            />
            <div className="foot">
              <span />
              <button onClick={() => onChange({ service_min: undefined, service_max: undefined })}>Clear</button>
            </div>
          </>
        );
      case "contract":
        return (
          <>
            <CheckList options={options?.contract_statuses ?? []} selected={query.contract} onToggle={(v) => onChange({ contract: toggle(query.contract, v) })} />
            <div className="foot">
              <span />
              <button onClick={() => onChange({ contract: undefined })}>Clear</button>
            </div>
          </>
        );
      case "status":
        return (
          <>
            <CheckList options={options?.statuses ?? []} selected={query.status} onToggle={(v) => onChange({ status: toggle(query.status, v) })} />
            <div className="foot">
              <span />
              <button onClick={() => onChange({ status: undefined })}>Clear</button>
            </div>
          </>
        );
    }
  };

  return (
    <div className="filters" ref={barRef}>
      <span className="filter-label">Filter</span>
      {FILTER_ORDER.map((k) => (
        <div className="chip-wrap" key={k}>
          <button
            className={`chip${chips[k].on ? " on" : ""}`}
            data-filter={k}
            aria-expanded={open === k}
            aria-haspopup="dialog"
            onClick={() => setOpen(open === k ? null : k)}
          >
            {chips[k].label} <span className="caret">▾</span>
          </button>
          {open === k && (
            <div className="popover" role="dialog" aria-label={`${k} filter`}>
              {popover(k)}
            </div>
          )}
        </div>
      ))}
      {nActive > 0 && (
        <button className="clear-btn" onClick={onClear}>
          Clear all
        </button>
      )}
      {total != null && (
        <span className="result-count" aria-live="polite">
          {total.toLocaleString()} players
        </span>
      )}
      {onExport && (
        <button className="clear-btn" onClick={onExport} disabled={exporting} title="Download every matching row as CSV">
          {exporting ? "Exporting…" : "Export CSV"}
        </button>
      )}
      <div className="sort-group" role="group" aria-label="Sort by">
        {SORTS.map((s) => (
          <button key={s} className={`sort-btn${sort === s ? " active" : ""}`} aria-pressed={sort === s} onClick={() => onSort(s)}>
            {SORT_LABEL[s]}
            {sort === s && order === "asc" && <span className="dir">↑</span>}
          </button>
        ))}
      </div>
    </div>
  );
}
