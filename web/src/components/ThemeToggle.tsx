"use client";

import { useCallback, useEffect } from "react";

type Theme = "light" | "dark";

/** Current effective theme: explicit data-theme, else the OS preference. */
export function effectiveTheme(): Theme {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "light" || explicit === "dark") return explicit;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function toggleTheme() {
  const next: Theme = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  // Keep the browser chrome (mobile address bar) in step with the chosen theme.
  document.querySelectorAll('meta[name="theme-color"]').forEach((m) => {
    m.setAttribute("content", next === "dark" ? "#08090a" : "#fbfbfa");
  });
  try {
    localStorage.setItem("dp-theme", next);
  } catch {
    /* storage unavailable: theme still applies for this page view */
  }
}

export function ThemeToggle() {
  const onKey = useCallback((e: KeyboardEvent) => {
    if (e.key !== "t" || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t instanceof HTMLElement && t.closest("input, textarea, select, [contenteditable]")) return;
    if (document.querySelector('[aria-modal="true"]')) return;
    toggleTheme();
  }, []);
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onKey]);
  return (
    <button className="icon-btn" onClick={toggleTheme} aria-label="Toggle light/dark theme" title="Toggle theme (T)">
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor" />
      </svg>
    </button>
  );
}
