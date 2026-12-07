"use client";

import { useCallback, useEffect, useState } from "react";

/**
 * One query parameter as React state, limited to `allowed` values. Read after
 * mount (no Suspense boundary needed) and written with replaceState, so a
 * shared link reopens the same view without a history entry per click.
 * The first allowed value is the default and is left out of the URL.
 */
export function useUrlParam<T extends string>(key: string, allowed: readonly T[]): [T, (v: T) => void] {
  const [value, setValue] = useState<T>(allowed[0]);
  useEffect(() => {
    const v = new URLSearchParams(window.location.search).get(key);
    if (v && (allowed as readonly string[]).includes(v)) setValue(v as T);
    // `allowed` is a module constant at every call site.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const set = useCallback(
    (v: T) => {
      setValue(v);
      const sp = new URLSearchParams(window.location.search);
      if (v === allowed[0]) sp.delete(key);
      else sp.set(key, v);
      const qs = sp.toString();
      window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key],
  );
  return [value, set];
}
