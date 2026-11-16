import { describe, expect, it } from "vitest";
import { toCsv } from "./csv";
import players from "../../fixtures/players.json";
import type { RankingRow } from "./types";

describe("toCsv", () => {
  it("writes a header and one quoted-as-needed line per row", () => {
    const rows = players.slice(0, 3) as unknown as RankingRow[];
    const lines = toCsv(rows).trimEnd().split("\r\n");
    expect(lines[0].startsWith("rank_roc,rank_3yr,rank_surplus,name,")).toBe(true);
    expect(lines).toHaveLength(4);
    expect(lines[1]).toContain(String(rows[0].roc_war.mean));
  });

  it("quotes commas and quotes", () => {
    const r = { ...(players[0] as unknown as RankingRow), name: 'Smith, "Jr"' };
    expect(toCsv([r])).toContain('"Smith, ""Jr"""');
  });
});
