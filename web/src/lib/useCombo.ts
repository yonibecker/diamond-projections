"use client";

import { type KeyboardEvent, useEffect, useId, useState } from "react";

/**
 * Combobox wiring for a search input and its result list: ARIA roles and
 * ↑/↓ to move through the results, Enter to pick the highlighted one.
 */
export function useCombo(count: number, open: boolean, onPick: (i: number) => void) {
  const id = useId();
  const [active, setActive] = useState(0);
  useEffect(() => setActive(0), [count]);
  const shown = open && count > 0;
  return {
    input: {
      role: "combobox" as const,
      "aria-expanded": shown,
      "aria-controls": id,
      "aria-autocomplete": "list" as const,
      "aria-activedescendant": shown ? `${id}-${active}` : undefined,
      onKeyDown: (e: KeyboardEvent<HTMLInputElement>) => {
        if (!shown) return;
        if (e.key === "ArrowDown") {
          e.preventDefault();
          setActive((a) => (a + 1) % count);
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          setActive((a) => (a - 1 + count) % count);
        } else if (e.key === "Enter") {
          e.preventDefault();
          onPick(Math.min(active, count - 1));
        }
      },
    },
    list: { id, role: "listbox" as const },
    option: (i: number) => ({
      id: `${id}-${i}`,
      role: "option" as const,
      "aria-selected": i === active,
      className: i === active ? "active" : undefined,
      tabIndex: -1,
    }),
  };
}
