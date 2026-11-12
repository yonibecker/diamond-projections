"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useMeta } from "@/lib/hooks";
import { ThemeToggle } from "./ThemeToggle";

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
        <Link href="/methodology" className={path.startsWith("/methodology") ? "active" : undefined}>
          Methodology
        </Link>
      </nav>
      {children}
      <ThemeToggle />
    </header>
  );
}
