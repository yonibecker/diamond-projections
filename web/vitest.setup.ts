import "@testing-library/jest-dom/vitest";

// jsdom lacks ResizeObserver (used by the chart and table).
class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= RO as unknown as typeof ResizeObserver;
