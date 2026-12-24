"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import type { RankingsQuery, SortKey } from "@/lib/types";
import { parseQuery, serializeQuery, SORTS } from "@/lib/query";
import { useFilters, useRankings } from "@/lib/hooks";
import { TopBar } from "./TopBar";
import { FilterBar, FILTER_ORDER, type FilterKey } from "./FilterBar";
import { RankingsTable, type TableHandle } from "./RankingsTable";
import { DetailPanel } from "./DetailPanel";
import { ComparePanel } from "./ComparePanel";
import { HelpOverlay } from "./HelpOverlay";
import { KeyboardBar } from "./KeyboardBar";
import { SERIES } from "./bits";
import { playerHref } from "@/lib/format";
import { downloadCsv, fetchAll, toCsv } from "@/lib/csv";

const MAX_COMPARE = 4;
const UI_KEYS = ["player", "compare", "view"] as const;

/** Write URL state without a navigation. Next syncs useSearchParams with native history calls. */
function writeUrl(mutate: (sp: URLSearchParams) => void, mode: "push" | "replace") {
  const sp = new URLSearchParams(window.location.search);
  mutate(sp);
  const qs = sp.toString().replace(/%2C/gi, ",");
  const url = `${window.location.pathname}${qs ? `?${qs}` : ""}`;
  if (mode === "push") window.history.pushState(null, "", url);
  else window.history.replaceState(null, "", url);
}

const isTyping = (t: EventTarget | null) =>
  t instanceof HTMLElement && !!t.closest("input, textarea, select, [contenteditable='true']");

const isNarrow = () => window.matchMedia("(max-width: 900px)").matches;

export function RankingsView() {
  const router = useRouter();
  const sp = useSearchParams();
  const query = useMemo(() => parseQuery(new URLSearchParams(sp.toString())), [sp]);
  const sort = query.sort ?? "roc_war";
  const order = query.order ?? "desc";
  const playerParam = sp.get("player");
  const compareIds = useMemo(
    () => (sp.get("compare") ?? "").split(",").filter(Boolean).slice(0, MAX_COMPARE),
    [sp],
  );
  const compareOpen = sp.get("view") === "compare" && compareIds.length >= 2;

  const { rows, total, loading, stale, error, hasMore, loadMore } = useRankings(query);
  const { data: options } = useFilters();
  const selectedId = playerParam ?? rows[0]?.id ?? null;
  const selectedIndex = useMemo(() => rows.findIndex((r) => r.id === selectedId), [rows, selectedId]);

  const tableRef = useRef<TableHandle>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const [openFilter, setOpenFilter] = useState<FilterKey | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const exportCsv = useCallback(async () => {
    setExporting(true);
    try {
      const rows = await fetchAll({ ...query, limit: undefined, offset: undefined });
      downloadCsv(toCsv(rows), `diamond-projections-${new Date().toISOString().slice(0, 10)}.csv`);
    } catch (e) {
      window.alert(`Export failed: ${(e as Error).message}`);
    } finally {
      setExporting(false);
    }
  }, [query]);

  /* ---------- URL writers ---------- */

  const setQuery = useCallback((patch: Partial<RankingsQuery>, opts: { keepPlayer?: boolean } = {}) => {
    writeUrl((cur) => {
      // A new filter set starts a fresh selection (the old player may be filtered out); sorting keeps it.
      const ui = UI_KEYS.filter((k) => opts.keepPlayer || k !== "player").map((k) => [k, cur.get(k)] as const);
      const next = serializeQuery({ ...parseQuery(cur), ...patch, limit: undefined, offset: undefined });
      for (const [k, v] of ui) if (v != null) next.set(k, v);
      [...cur.keys()].forEach((k) => cur.delete(k));
      next.forEach((v, k) => cur.set(k, v));
    }, "replace");
    window.scrollTo({ top: 0 });
  }, []);

  const clearFilters = useCallback(() => {
    writeUrl((cur) => {
      for (const k of [...cur.keys()]) if (!(UI_KEYS as readonly string[]).includes(k) && k !== "sort" && k !== "order") cur.delete(k);
    }, "replace");
  }, []);

  const select = useCallback((id: string, opts?: { open?: boolean }) => {
    writeUrl((cur) => cur.set("player", id), "replace");
    if (opts?.open && isNarrow()) setSheetOpen(true);
  }, []);

  const setSort = useCallback(
    (key: SortKey, flip = false) => {
      if (flip || key === sort) setQuery({ sort: key, order: order === "desc" ? "asc" : "desc" }, { keepPlayer: true });
      else setQuery({ sort: key, order: "desc" }, { keepPlayer: true });
    },
    [sort, order, setQuery],
  );

  const setCompare = useCallback((ids: string[], view?: boolean) => {
    writeUrl((cur) => {
      if (ids.length) cur.set("compare", ids.join(","));
      else cur.delete("compare");
      if (view === true && ids.length >= 2) cur.set("view", "compare");
      if (view === false || ids.length < 2) cur.delete("view");
    }, "replace");
  }, []);

  const toggleCompare = useCallback(
    (id: string) => {
      if (compareIds.includes(id)) setCompare(compareIds.filter((x) => x !== id));
      else if (compareIds.length < MAX_COMPARE) setCompare([...compareIds, id]);
    },
    [compareIds, setCompare],
  );

  const move = useCallback(
    (delta: number) => {
      if (!rows.length) return;
      const next = Math.max(0, Math.min(rows.length - 1, (selectedIndex < 0 ? -1 : selectedIndex) + delta));
      select(rows[next].id);
      tableRef.current?.scrollToIndex(next);
      if (next >= rows.length - 5) loadMore();
    },
    [rows, selectedIndex, select, loadMore],
  );

  /* ---------- search box (debounced into the URL) ---------- */

  const [text, setText] = useState(query.q ?? "");
  const lastPushed = useRef(query.q ?? "");
  useEffect(() => {
    // External URL change (back button, clear all): sync the box.
    if ((query.q ?? "") !== lastPushed.current) {
      lastPushed.current = query.q ?? "";
      setText(query.q ?? "");
    }
  }, [query.q]);
  useEffect(() => {
    if (text === lastPushed.current) return;
    const t = setTimeout(() => {
      lastPushed.current = text;
      setQuery({ q: text.trim() || undefined });
    }, 180);
    return () => clearTimeout(t);
  }, [text, setQuery]);

  /* ---------- keyboard ---------- */

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isTyping(e.target)) {
        if (e.key === "Escape" && e.target === searchRef.current) searchRef.current?.blur();
        if ((e.key === "ArrowDown" || e.key === "Enter") && e.target === searchRef.current) {
          e.preventDefault();
          searchRef.current?.blur();
          move(e.key === "Enter" ? 0 : 1);
        }
        return;
      }
      if (helpOpen || compareOpen || document.querySelector('[aria-modal="true"]')) return;
      const k = e.key === "/" && e.shiftKey ? "?" : e.key;
      if (k === "j" || k === "ArrowDown") {
        e.preventDefault();
        move(1);
      } else if (k === "k" || k === "ArrowUp") {
        e.preventDefault();
        move(-1);
      } else if (k === "/") {
        e.preventDefault();
        searchRef.current?.focus();
        searchRef.current?.select();
      } else if (k === "f" || k === "F") {
        e.preventDefault();
        const i = openFilter ? FILTER_ORDER.indexOf(openFilter) : -1;
        setOpenFilter(i + 1 < FILTER_ORDER.length ? FILTER_ORDER[i + 1] : null);
      } else if (k === "s") {
        setSort(SORTS[(SORTS.indexOf(sort) + 1) % SORTS.length]);
      } else if (k === "S") {
        setSort(sort, true);
      } else if (k === "c" || k === "C") {
        if (selectedId) toggleCompare(selectedId);
      } else if (k === "v" || k === "V") {
        if (compareIds.length >= 2) setCompare(compareIds, true);
      } else if (k === "x" || k === "X") {
        setCompare([]);
      } else if (k === "Enter") {
        // On a focused link or button, Enter is that control's own.
        if (selectedId && !(e.target instanceof Element && e.target.closest("a, button"))) router.push(playerHref(selectedId));
      } else if (k === "Escape") {
        if (openFilter) setOpenFilter(null);
        else if (sheetOpen) setSheetOpen(false);
      } else if (k === "?") {
        setHelpOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [router, move, helpOpen, compareOpen, openFilter, setSort, sort, selectedId, toggleCompare, compareIds, setCompare, sheetOpen]);

  const compareNames = useMemo(() => {
    const byId = new Map(rows.map((r) => [r.id, r.name]));
    return compareIds.map((id) => byId.get(id) ?? id);
  }, [rows, compareIds]);

  return (
    <>
      <TopBar>
        <label className="search">
          <span className="sr-only">Search players</span>
          <input
            ref={searchRef}
            type="search"
            placeholder="Search players…"
            value={text}
            onChange={(e) => setText(e.target.value)}
            autoComplete="off"
            spellCheck={false}
          />
          <span className="kbd">/</span>
        </label>
      </TopBar>
      <FilterBar
        query={query}
        options={options}
        onChange={(patch) => setQuery(patch)}
        onClear={clearFilters}
        sort={sort}
        order={order}
        onSort={(k) => setSort(k)}
        total={total}
        open={openFilter}
        setOpen={setOpenFilter}
        onExport={exportCsv}
        exporting={exporting}
      />
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Rankings</h1>
        <div style={{ minWidth: 0 }} className={stale ? "stale" : undefined} aria-busy={stale}>
          {error && <div className="error-box">Couldn’t load rankings: {error.message}</div>}
          <RankingsTable
            ref={tableRef}
            rows={rows}
            total={total}
            loading={loading}
            hasMore={hasMore}
            loadMore={loadMore}
            sort={sort}
            order={order}
            onSort={(k) => setSort(k)}
            selectedId={selectedId}
            compareIds={compareIds}
            onSelect={select}
          />
        </div>
        <DetailPanel
          id={selectedId}
          open={sheetOpen}
          onClose={() => setSheetOpen(false)}
          inCompare={!!selectedId && compareIds.includes(selectedId)}
          compareFull={compareIds.length >= MAX_COMPARE}
          onToggleCompare={toggleCompare}
        />
      </div>

      {compareIds.length > 0 && !compareOpen && (
        <div className="cmp-tray" role="region" aria-label="Compare tray">
          <span className="lbl">Compare</span>
          <div className="pills">
            {compareIds.map((id, i) => (
              <span className="cmp-pill" key={id}>
                <i style={{ background: SERIES[i] }} />
                {compareNames[i]}
                <button aria-label={`Remove ${compareNames[i]} from compare`} onClick={() => toggleCompare(id)}>
                  ×
                </button>
              </span>
            ))}
          </div>
          <button className="btn primary" disabled={compareIds.length < 2} onClick={() => setCompare(compareIds, true)}>
            {compareIds.length < 2 ? "Add 1 more" : `View ${compareIds.length}`} <kbd>V</kbd>
          </button>
        </div>
      )}
      {compareOpen && (
        <ComparePanel ids={compareIds} onRemove={toggleCompare} onClose={() => setCompare(compareIds, false)} />
      )}
      {helpOpen && <HelpOverlay onClose={() => setHelpOpen(false)} />}
      <KeyboardBar />
    </>
  );
}
