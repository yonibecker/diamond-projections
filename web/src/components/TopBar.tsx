"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useMeta } from "@/lib/hooks";
import { ThemeToggle } from "./ThemeToggle";
import type { MetaResponse } from "@/lib/types";

// Viewer's local day: the timestamps are UTC, so a US evening ingest would read as tomorrow in UTC.
const fmtDay = (iso: string) =>
  new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

/** "Data updated <day>", with each source's last ingest in the tooltip. */
function DataUpdated({ meta }: { meta: MetaResponse }) {
  if (!meta.data_updated_at) return null;
  const title = meta.data_sources
    .map((d) => `${d.source}: ${d.updated_at ? fmtDay(d.updated_at) : "no data"}`)
    .join("\n");
  return (
    <span className="data-updated" title={`Last new data per source\n${title}`}>
      Data updated <time dateTime={meta.data_updated_at}>{fmtDay(meta.data_updated_at)}</time>
    </span>
  );
}

export function TopBar({ children }: { children?: React.ReactNode }) {
  const path = usePathname();
  const { data: meta } = useMeta();
  return (
    <header className="topbar">
      <Link href="/" className="brand">
        <span className="mark" aria-hidden="true" />
        <span>
          Diamond<span className="label-long"> Projections</span>
        </span>
        {meta && <span className="meta">v{meta.model_version.replace(/-fixture$/, "")}</span>}
        {meta?.is_fixture && (
          <span className="fixture-badge" title="Bundled fixture data: fictional players, simulated numbers">
            Fixture data
          </span>
        )}
      </Link>
      <nav className="nav" aria-label="Primary">
        <Link href="/" className={path === "/" ? "active" : undefined}>
          Rankings
        </Link>
        <Link href="/teams" className={path.startsWith("/teams") ? "active" : undefined}>
          Teams
        </Link>
        <Link href="/planner" className={path.startsWith("/planner") ? "active" : undefined}>
          Planner
        </Link>
        <Link href="/trade" className={path.startsWith("/trade") ? "active" : undefined}>
          Trade
        </Link>
        <Link href="/market" className={path.startsWith("/market") ? "active" : undefined}>
          Market
        </Link>
        <Link href="/free-agents" className={path.startsWith("/free-agents") ? "active" : undefined}>
          Free agents
        </Link>
        <Link href="/extension" className={path.startsWith("/extension") ? "active" : undefined}>
          Contracts
        </Link>
        <Link href="/decisions" className={path.startsWith("/decisions") ? "active" : undefined}>
          Decisions
        </Link>
        <Link href="/track-record" className={path.startsWith("/track-record") ? "active" : undefined}>
          Track record
        </Link>
      </nav>
      {/* Pushes page-specific tools right, so the nav sits in the same place on every page. */}
      <span className="topbar-spacer" aria-hidden="true" />
      {children}
      {meta && <DataUpdated meta={meta} />}
      <ThemeToggle />
    </header>
  );
}
