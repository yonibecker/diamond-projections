"use client";

import { useMeta } from "@/lib/hooks";

export function KeyboardBar({ showKeys = true }: { showKeys?: boolean }) {
  const { data: meta } = useMeta();
  return (
    <footer className="kbd-bar">
      {showKeys && (
        <span className="keys" style={{ gap: 20 }}>
          <span>
            <kbd>J</kbd>
            <kbd>K</kbd> row
          </span>
          <span>
            <kbd>/</kbd> search
          </span>
          <span>
            <kbd>F</kbd> filter
          </span>
          <span>
            <kbd>S</kbd> sort
          </span>
          <span>
            <kbd>C</kbd> compare
          </span>
          <span>
            <kbd>?</kbd> help
          </span>
        </span>
      )}
      {meta && (
        <span className="asof">
          As of {meta.as_of_date} · pool {meta.pool.first_debut_season}–{meta.pool.last_debut_season} · v{meta.model_version}
        </span>
      )}
    </footer>
  );
}
