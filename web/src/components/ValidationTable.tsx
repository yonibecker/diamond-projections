"use client";

import { useMeta } from "@/lib/hooks";

/** Renders /meta.validation; null values show as "pending" slots. */
export function ValidationTable() {
  const { data: meta, error } = useMeta();
  if (error) return <p className="pending">Couldn’t load validation metrics.</p>;
  const rows = meta?.validation ?? [];
  return (
    <table>
      <thead>
        <tr>
          <th>Metric</th>
          <th style={{ textAlign: "right" }}>Value</th>
          <th>Note</th>
        </tr>
      </thead>
      <tbody>
        {!meta && (
          <tr>
            <td colSpan={3} className="mute">
              Loading…
            </td>
          </tr>
        )}
        {rows.map((m) => (
          <tr key={m.label}>
            <td>{m.label}</td>
            <td className="num">{m.value == null ? <span className="pending">pending</span> : m.value}</td>
            <td className="mute">{m.note ?? ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
