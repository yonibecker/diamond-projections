"use client";

import { useEffect, useRef } from "react";

const KEYS: [string[], string][] = [
  [["J", "↓"], "Next row"],
  [["K", "↑"], "Previous row"],
  [["Enter"], "Open the player's full page"],
  [["/"], "Search players"],
  [["F"], "Open filters (F again cycles)"],
  [["S"], "Cycle sort: RoC → 3-yr → Surplus"],
  [["⇧", "S"], "Flip sort order"],
  [["C"], "Add / remove selected player to compare"],
  [["V"], "Open compare view (2–4 players)"],
  [["X"], "Clear compare"],
  [["T"], "Toggle light / dark theme"],
  [["Esc"], "Close popover, sheet, or dialog"],
  [["?"], "This help"],
];

export function HelpOverlay({ onClose }: { onClose(): void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.key === "?" || (e.key === "/" && e.shiftKey)) {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="sheet" style={{ width: "min(420px, 100%)" }} role="dialog" aria-modal="true" aria-label="Keyboard shortcuts" tabIndex={-1} ref={ref}>
        <div className="sheet-head">
          <h2>Keyboard</h2>
          <button className="btn" onClick={onClose}>
            Close <kbd>Esc</kbd>
          </button>
        </div>
        <dl className="help-grid">
          {KEYS.map(([keys, desc]) => (
            <div key={desc} style={{ display: "contents" }}>
              <dt>
                {keys.map((k) => (
                  <kbd key={k}>{k}</kbd>
                ))}
              </dt>
              <dd>{desc}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}
