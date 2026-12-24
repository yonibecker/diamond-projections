"use client";

import Link from "next/link";
import { useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type Ref } from "react";
import { useWindowVirtualizer } from "@tanstack/react-virtual";
import type { RankingRow, SortKey, SortOrder } from "@/lib/types";
import { fmtMoney, fmtRankDelta, fmtWar, playerHref } from "@/lib/format";
import { STATUS_LABEL } from "@/lib/labels";
import { Avatar, BandBar, OrgLabel, StatusChip } from "./bits";

export const ROW_HEIGHT = 53;

export interface TableHandle {
  scrollToIndex(index: number): void;
}

interface Props {
  rows: RankingRow[];
  total: number | null;
  loading: boolean;
  hasMore: boolean;
  loadMore(): void;
  sort: SortKey;
  order: SortOrder;
  onSort(key: SortKey): void;
  selectedId: string | null;
  compareIds: string[];
  onSelect(id: string, opts?: { open?: boolean }): void;
  ref?: Ref<TableHandle>;
}

const SORT_COLS: { key: SortKey; label: string; cls: string }[] = [
  { key: "roc_war", label: "RoC fWAR", cls: "h-roc" },
  { key: "war_3yr", label: "3-yr", cls: "h-3yr" },
  { key: "surplus", label: "Surplus $M", cls: "h-surplus" },
];

export function RankingsTable({
  rows,
  total,
  loading,
  hasMore,
  loadMore,
  sort,
  order,
  onSort,
  selectedId,
  compareIds,
  onSelect,
  ref,
}: Props) {
  const bodyRef = useRef<HTMLTableSectionElement>(null);
  const [scrollMargin, setScrollMargin] = useState(0);

  // The table sits below the top bar and filter row; the window virtualizer
  // needs that offset. Re-measure when the filter row wraps.
  useLayoutEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    const measure = () => setScrollMargin(el.getBoundingClientRect().top + window.scrollY);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(document.body);
    return () => ro.disconnect();
  }, []);

  const virtualizer = useWindowVirtualizer({
    count: rows.length,
    estimateSize: () => ROW_HEIGHT,
    overscan: 12,
    scrollMargin,
  });

  useImperativeHandle(
    ref,
    () => ({
      scrollToIndex(index: number) {
        // Keep the row clear of the sticky header (top bar + thead) and the fixed footer.
        const top = scrollMargin + index * ROW_HEIGHT;
        const thead = bodyRef.current?.parentElement?.querySelector("thead");
        const headerH = (thead?.offsetHeight ?? 36) + ((document.querySelector(".topbar") as HTMLElement | null)?.offsetHeight ?? 53);
        const footerH = ((document.querySelector(".kbd-bar") as HTMLElement | null)?.offsetHeight ?? 0) + 8;
        const viewTop = window.scrollY + headerH;
        const viewBottom = window.scrollY + window.innerHeight - footerH;
        if (top < viewTop) window.scrollTo({ top: top - headerH });
        else if (top + ROW_HEIGHT > viewBottom) window.scrollTo({ top: top + ROW_HEIGHT - window.innerHeight + footerH });
      },
    }),
    [scrollMargin],
  );

  const items = virtualizer.getVirtualItems();
  const lastIndex = items.length ? items[items.length - 1].index : -1;
  useEffect(() => {
    if (hasMore && lastIndex >= rows.length - 40) loadMore();
  }, [lastIndex, rows.length, hasMore, loadMore]);

  // Shared band axis: 0 .. max p90 across loaded rows, rounded up to 10.
  const bandMax = useMemo(() => {
    const m = rows.reduce((acc, r) => Math.max(acc, r.roc_war.p90), 10);
    return Math.ceil(m / 10) * 10;
  }, [rows]);

  const compareSet = useMemo(() => new Set(compareIds), [compareIds]);
  const padTop = items.length ? items[0].start - scrollMargin : 0;
  const padBottom = items.length ? virtualizer.getTotalSize() - (items[items.length - 1].end - scrollMargin) : 0;

  return (
    <div className="table-wrap">
      <table className="rankings" aria-rowcount={total ?? undefined}>
        <thead>
          <tr>
            <th className="h-rank" scope="col" title={`Overall rank by ${sort === "roc_war" ? "RoC fWAR" : sort === "war_3yr" ? "3-yr fWAR" : "surplus"}`}>
              #
            </th>
            <th className="h-player" scope="col">Player</th>
            <th className="h-status" scope="col">Status</th>
            {SORT_COLS.map((c) => (
              <th
                key={c.key}
                scope="col"
                className={`num ${c.cls}${sort === c.key ? " sorted" : ""}`}
                aria-sort={sort === c.key ? (order === "desc" ? "descending" : "ascending") : "none"}
              >
                <button onClick={() => onSort(c.key)}>
                  {c.label}
                  {sort === c.key && <span aria-hidden="true">{order === "desc" ? " ↓" : " ↑"}</span>}
                </button>
              </th>
            ))}
            <th className="num h-band" scope="col" title="Rest-of-career fWAR, 10th–90th percentile">
              p10 — p90
            </th>
            <th className="num h-age" scope="col">Age</th>
          </tr>
        </thead>
        <tbody ref={bodyRef}>
          {padTop > 0 && (
            <tr className="spacer" aria-hidden="true">
              <td colSpan={8} style={{ height: padTop }} />
            </tr>
          )}
          {items.map((vi) => {
            const r = rows[vi.index];
            const delta = fmtRankDelta(r.rank_delta);
            const sel = r.id === selectedId;
            return (
              <tr
                key={r.id}
                className={`data${sel ? " sel" : ""}`}
                aria-selected={sel}
                aria-rowindex={vi.index + 2}
                data-id={r.id}
                onClick={() => onSelect(r.id, { open: true })}
              >
                <td className="rank h-rank">
                  {r.ranks[sort]}
                  <span className={`delta ${delta.dir}`} title="Rank change since last snapshot">
                    {delta.text}
                  </span>
                </td>
                <td className="h-player">
                  <div className="player">
                    <Avatar
                      src={r.headshot_url}
                      name={r.name}
                      className={`avatar${compareSet.has(r.id) ? " cmp" : ""}`}
                    />
                    <div>
                      {/* Selected first, so Back returns to this row. */}
                      <Link
                        href={playerHref(r.id)}
                        prefetch={false}
                        className="name row-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelect(r.id);
                        }}
                      >
                        {r.name}
                      </Link>
                      <div className="sub">
                        {r.position}
                        <span className="sep">·</span>
                        <OrgLabel org={r.org} logo={r.org_logo_url} />
                        {r.level !== "MLB" && (
                          <>
                            <span className="sep">·</span>
                            {r.level}
                          </>
                        )}
                        <span className="status-inline">
                          <span className="sep">·</span>
                          {STATUS_LABEL[r.status]}
                          <span className="sep">·</span>
                          {fmtWar(r.age)}
                        </span>
                      </div>
                    </div>
                  </div>
                </td>
                <td className="h-status">
                  <StatusChip status={r.status} />
                </td>
                <td className="num h-roc">
                  <span className="metric-cell">
                    {fmtWar(r.roc_war.mean)}
                    <span className="sub">fWAR</span>
                  </span>
                </td>
                <td className="num h-3yr">{fmtWar(r.war_3yr.mean)}</td>
                <td className={`num h-surplus ${r.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                  {fmtMoney(r.surplus_m.mean)}
                </td>
                <td className="num h-band">
                  <span className="band">
                    <BandBar band={r.roc_war} max={bandMax} />
                    <span className="range">
                      {fmtWar(r.roc_war.p10, 0)}–{fmtWar(r.roc_war.p90, 0)}
                    </span>
                  </span>
                </td>
                <td className="num h-age">{fmtWar(r.age)}</td>
              </tr>
            );
          })}
          {padBottom > 0 && (
            <tr className="spacer" aria-hidden="true">
              <td colSpan={8} style={{ height: padBottom }} />
            </tr>
          )}
          {(loading || hasMore) && (
            <tr className="loading-row">
              <td colSpan={8}>{loading && rows.length === 0 ? "Loading rankings…" : "Loading more…"}</td>
            </tr>
          )}
        </tbody>
      </table>
      {!loading && rows.length === 0 && <div className="empty">No players match these filters.</div>}
    </div>
  );
}
