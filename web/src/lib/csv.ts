import { api } from "./api";
import type { RankingRow, RankingsQuery } from "./types";

const COLUMNS: [string, (r: RankingRow) => string | number | null][] = [
  ["rank_roc", (r) => r.ranks.roc_war],
  ["rank_3yr", (r) => r.ranks.war_3yr],
  ["rank_surplus", (r) => r.ranks.surplus],
  ["name", (r) => r.name],
  ["position", (r) => r.position],
  ["age", (r) => r.age],
  ["org", (r) => r.org ?? "FA"],
  ["level", (r) => r.level],
  ["status", (r) => r.status],
  ["contract", (r) => r.contract_status],
  ["service", (r) => r.service_time.display],
  ["roc_mean", (r) => r.roc_war.mean],
  ["roc_p10", (r) => r.roc_war.p10],
  ["roc_p50", (r) => r.roc_war.p50],
  ["roc_p90", (r) => r.roc_war.p90],
  ["war3_mean", (r) => r.war_3yr.mean],
  ["war3_p10", (r) => r.war_3yr.p10],
  ["war3_p90", (r) => r.war_3yr.p90],
  ["surplus_mean_m", (r) => r.surplus_m.mean],
  ["surplus_p10_m", (r) => r.surplus_m.p10],
  ["surplus_p90_m", (r) => r.surplus_m.p90],
  ["model", (r) => r.model_source],
  ["id", (r) => r.id],
];

const cell = (v: string | number | null) => {
  if (v == null) return "";
  const s = String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function toCsv(rows: RankingRow[]): string {
  const lines = [COLUMNS.map(([h]) => h).join(",")];
  for (const r of rows) lines.push(COLUMNS.map(([, f]) => cell(f(r))).join(","));
  return lines.join("\r\n") + "\r\n";
}

/** Every row matching `query` (in its sort order), paging the API 1,000 at a time. */
export async function fetchAll(query: RankingsQuery): Promise<RankingRow[]> {
  const out: RankingRow[] = [];
  for (let offset = 0; ; offset += 1000) {
    const page = await api.rankings({ ...query, limit: 1000, offset });
    out.push(...page.items);
    if (out.length >= page.total || page.items.length === 0) return out;
  }
}

export function downloadCsv(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
