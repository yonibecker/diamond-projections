/** Case- and accent-insensitive fold for search ("Peña" -> "pena"). */
export const fold = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();

/** Fixed decimals, never "-0.0". */
export const fmtWar = (n: number, d = 1) => (Number(n.toFixed(d)) || 0).toFixed(d);

/** "+$12M", "−$4M". Uses a real minus sign so columns align in mono. */
export function fmtMoney(n: number): string {
  const r = Math.round(n);
  if (r === 0) return "$0M";
  return `${r > 0 ? "+" : "−"}$${Math.abs(r)}M`;
}

/** A player's full page. */
export const playerHref = (id: string) => `/players/${encodeURIComponent(id)}`;

export function initials(name: string): string {
  return name
    .replace(/#\d+$/, "")
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => w[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();
}

/** "'14–'22" or "'14–" for active. */
export function fmtEra(debut: number, final: number | null): string {
  const yy = (y: number) => `'${String(y % 100).padStart(2, "0")}`;
  return `${yy(debut)}–${final == null ? "" : yy(final)}`;
}

export function fmtRankDelta(d: number | null): { text: string; dir: "up" | "down" | "flat" | "new" } {
  if (d == null) return { text: "new", dir: "new" };
  if (d > 0) return { text: `▲${d}`, dir: "up" };
  if (d < 0) return { text: `▼${Math.abs(d)}`, dir: "down" };
  return { text: "·", dir: "flat" };
}

/** Nice tick step for an axis spanning `range` with roughly `target` ticks. */
export function niceStep(range: number, target = 4): number {
  if (range <= 0) return 1;
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
  return step * mag;
}

/** A calendar date ("2026-11-15") in the viewer's locale; noon avoids a timezone day shift. */
export const fmtDate = (iso: string, opts: Intl.DateTimeFormatOptions = { month: "short", day: "numeric", year: "numeric" }) =>
  new Date(`${iso.slice(0, 10)}T12:00:00`).toLocaleDateString(undefined, opts);

/** "1 option left (used 2023, 2024)", "Out of options", or the consent note. */
/** "Declined SEA's, 2026" / "Accepted NYY's, 2025; …", oldest first. */
export function fmtQOs(qos: { offseason: number; club: string; decision: string }[]): string {
  return qos
    .map((q) => `${q.decision === "accepted" ? "Accepted" : "Declined"} ${q.club}'s, ${q.offseason}`)
    .join("; ");
}

export function fmtOptions(o: { on_40man: boolean; used: number[]; left: number; optionable: boolean }): string {
  if (!o.on_40man) return "Not on the 40-man roster";
  if (!o.optionable) return "On the 40-man · 5+ years of service: he can refuse an option";
  const used = o.used.length ? ` (used ${o.used.join(", ")})` : "";
  if (o.left === 0) return `On the 40-man · out of options${used}`;
  return `On the 40-man · ${o.left} option${o.left === 1 ? "" : "s"} left${used}`;
}
