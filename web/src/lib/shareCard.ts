/**
 * Share graphics (1200×675, Twitter's 16:9) drawn on a canvas in the browser:
 * a player card and a trade card. Always the dark theme. Headshots and logos
 * load with CORS; if MLB's CDN refuses, the card falls back to initials / text
 * (a tainted canvas can't be exported).
 */
import type { PlayerDetail, TrajectoryResponse } from "./types";
import { CONTRACT_LABEL, ORG_NAMES } from "./labels";
import { fmtMoney, fmtWar, initials } from "./format";

export const CARD_W = 1200;
export const CARD_H = 675;
const SCALE = 2; // draw at 2400×1350 for crisp text

const C = {
  bg: "#0b0d10",
  elev: "#12151a",
  elev2: "#171b22",
  border: "#22272f",
  fg: "#e8eaee",
  dim: "#9aa1ad",
  mute: "#6b7280",
  accent: "#6aa06a",
  accentDim: "#3a5e3e",
  pos: "#6ac1b3",
  neg: "#d68e6a",
};

/** The page's resolved font stacks (next/font hashes the family names). */
function fonts() {
  const css = getComputedStyle(document.documentElement);
  const pick = (v: string, fallback: string) => (css.getPropertyValue(v).trim() || fallback);
  return {
    sans: pick("--font-inter", "Inter, system-ui, sans-serif"),
    mono: pick("--font-jetbrains", "Menlo, monospace"),
    display: pick("--font-fraunces", "Georgia, serif"),
  };
}

function loadImage(src: string | null | undefined): Promise<HTMLImageElement | null> {
  if (!src) return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
    setTimeout(() => resolve(null), 4000);
  });
}

/** True if drawing `img` would leave the canvas exportable. */
function exportable(img: HTMLImageElement): boolean {
  try {
    const c = document.createElement("canvas");
    c.width = c.height = 1;
    const x = c.getContext("2d")!;
    x.drawImage(img, 0, 0, 1, 1);
    x.getImageData(0, 0, 1, 1);
    return true;
  } catch {
    return false;
  }
}

async function safeImage(src: string | null | undefined) {
  const img = await loadImage(src);
  return img && exportable(img) ? img : null;
}

function canvas(): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = CARD_W * SCALE;
  c.height = CARD_H * SCALE;
  const ctx = c.getContext("2d")!;
  ctx.scale(SCALE, SCALE);
  ctx.fillStyle = C.bg;
  ctx.fillRect(0, 0, CARD_W, CARD_H);
  return [c, ctx];
}

function text(
  ctx: CanvasRenderingContext2D,
  s: string,
  x: number,
  y: number,
  font: string,
  color: string,
  align: CanvasTextAlign = "left",
  maxWidth?: number,
) {
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(s, x, y, maxWidth);
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number, fill: string, stroke?: string) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

/** Brand mark + name top-left, date / model top-right. */
function header(ctx: CanvasRenderingContext2D, f: ReturnType<typeof fonts>, right: string) {
  ctx.save();
  ctx.translate(56, 58);
  ctx.rotate(Math.PI / 4);
  ctx.fillStyle = C.accent;
  ctx.fillRect(-9, -9, 18, 18);
  ctx.restore();
  text(ctx, "Diamond Projections", 80, 66, `700 24px ${f.display}`, C.fg);
  text(ctx, right, CARD_W - 48, 66, `500 15px ${f.mono}`, C.mute, "right");
  ctx.fillStyle = C.border;
  ctx.fillRect(48, 96, CARD_W - 96, 1);
}

function footer(ctx: CanvasRenderingContext2D, f: ReturnType<typeof fonts>, note: string) {
  text(ctx, note, 48, CARD_H - 30, `400 14px ${f.sans}`, C.mute);
}

function avatar(ctx: CanvasRenderingContext2D, img: HTMLImageElement | null, name: string, x: number, y: number, size: number, f: ReturnType<typeof fonts>) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(x + size / 2, y + size / 2, size / 2, 0, Math.PI * 2);
  ctx.closePath();
  ctx.fillStyle = C.elev2;
  ctx.fill();
  ctx.clip();
  if (img) ctx.drawImage(img, x, y, size, size);
  else text(ctx, initials(name), x + size / 2, y + size / 2 + size * 0.16, `700 ${Math.round(size * 0.42)}px ${f.display}`, C.dim, "center");
  ctx.restore();
}

const money = (n: number) => fmtMoney(n).replace("−", "-");

export interface CardMeta {
  asOf: string;
  modelVersion: string;
}

const dateLabel = (iso: string) =>
  new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });

/* ---------------- Player card ---------------- */

export async function playerCard(p: PlayerDetail, traj: TrajectoryResponse | undefined, meta: CardMeta): Promise<HTMLCanvasElement> {
  await document.fonts?.ready;
  const f = fonts();
  const [c, ctx] = canvas();
  header(ctx, f, `${dateLabel(meta.asOf)} · model ${meta.modelVersion}`);

  // Identity
  const [head, logo] = await Promise.all([safeImage(p.headshot_url), safeImage(p.org_logo_url)]);
  avatar(ctx, head, p.name, 48, 126, 116, f);
  text(ctx, p.name, 188, 176, `700 50px ${f.display}`, C.fg, "left", 700);
  const team = p.org ? (ORG_NAMES[p.org] ?? p.org) : "Free agent";
  let x = 188;
  if (logo) {
    ctx.drawImage(logo, x, 196, 26, 26);
    x += 34;
  }
  text(ctx, `${p.position} · ${team} · age ${fmtWar(p.age)} · ${CONTRACT_LABEL[p.contract_status]}`, x, 217, `500 19px ${f.sans}`, C.dim);
  text(ctx, `#${p.ranks.roc_war} of all players by rest-of-career WAR`, 188, 250, `500 16px ${f.mono}`, C.accent);

  // Metric tiles
  const tiles: [string, string, string, string][] = [
    ["REST OF CAREER", fmtWar(p.roc_war.mean), "fWAR", `${fmtWar(p.roc_war.p10, 0)}–${fmtWar(p.roc_war.p90, 0)} p10–p90`],
    ["NEXT 3 YEARS", fmtWar(p.war_3yr.mean), "fWAR", `${fmtWar(p.war_3yr.p10)}–${fmtWar(p.war_3yr.p90)} p10–p90`],
    ["SURPLUS VALUE", money(p.surplus_m.mean), "", `${money(p.surplus_m.p10)} to ${money(p.surplus_m.p90)}`],
  ];
  const tw = (CARD_W - 96 - 2 * 16) / 3;
  tiles.forEach(([k, v, unit, sub], i) => {
    const tx = 48 + i * (tw + 16);
    roundRect(ctx, tx, 284, tw, 124, 10, C.elev, C.border);
    text(ctx, k, tx + 22, 316, `600 13px ${f.sans}`, C.mute);
    const color = i === 2 ? (p.surplus_m.mean >= 0 ? C.pos : C.neg) : C.fg;
    text(ctx, v, tx + 22, 370, `600 44px ${f.mono}`, color);
    if (unit) {
      ctx.font = `600 44px ${f.mono}`;
      const w = ctx.measureText(v).width;
      text(ctx, unit, tx + 30 + w, 370, `500 16px ${f.sans}`, C.mute);
    }
    text(ctx, sub, tx + 22, 394, `400 14px ${f.mono}`, C.dim);
  });

  // Trajectory chart
  if (traj && (traj.past.length || traj.projected.length)) drawTrajectory(ctx, f, traj, 48, 432, CARD_W - 96, 186);
  footer(ctx, f, "Projected fWAR from 1,000 simulated careers built on historical comparables. Mean shown; band is p10–p90.");
  return c;
}

function drawTrajectory(ctx: CanvasRenderingContext2D, f: ReturnType<typeof fonts>, t: TrajectoryResponse, x: number, y: number, w: number, h: number) {
  roundRect(ctx, x, y, w, h, 10, C.elev, C.border);
  const pad = { l: 44, r: 20, t: 24, b: 30 };
  const past = t.past.slice(-6);
  const proj = t.projected.slice(0, 12);
  const seasons = [...past.map((p) => p.season), ...proj.map((p) => p.season)];
  if (!seasons.length) return;
  const s0 = Math.min(...seasons);
  const s1 = Math.max(...seasons);
  const vals = [...past.map((p) => p.war), ...proj.flatMap((p) => [p.p10, p.p90])];
  const lo = Math.min(0, ...vals);
  const hi = Math.max(1, ...vals);
  const X = (s: number) => x + pad.l + ((s - s0) / Math.max(1, s1 - s0)) * (w - pad.l - pad.r);
  const Y = (v: number) => y + h - pad.b - ((v - lo) / (hi - lo)) * (h - pad.t - pad.b);

  // zero line + labels
  ctx.strokeStyle = C.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x + pad.l, Y(0));
  ctx.lineTo(x + w - pad.r, Y(0));
  ctx.stroke();
  text(ctx, fmtWar(hi, 0), x + pad.l - 10, Y(hi) + 5, `400 12px ${f.mono}`, C.mute, "right");
  text(ctx, "0", x + pad.l - 10, Y(0) + 5, `400 12px ${f.mono}`, C.mute, "right");
  for (const s of [s0, proj[0]?.season, s1].filter((v): v is number => v != null))
    text(ctx, String(s), X(s), y + h - 10, `400 12px ${f.mono}`, C.mute, "center");
  text(ctx, "fWAR by season", x + w - pad.r, y + 18, `500 12px ${f.sans}`, C.mute, "right");

  // band
  if (proj.length) {
    ctx.beginPath();
    proj.forEach((p, i) => (i ? ctx.lineTo(X(p.season), Y(p.p90)) : ctx.moveTo(X(p.season), Y(p.p90))));
    [...proj].reverse().forEach((p) => ctx.lineTo(X(p.season), Y(p.p10)));
    ctx.closePath();
    ctx.fillStyle = "rgba(106,160,106,0.22)";
    ctx.fill();
  }
  // past line
  const line = (pts: [number, number][], color: string, width: number) => {
    if (pts.length < 2) return;
    ctx.beginPath();
    pts.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.stroke();
  };
  const pastPts: [number, number][] = past.map((p) => [X(p.season), Y(p.war)]);
  line(pastPts, C.dim, 2.5);
  const projPts: [number, number][] = proj.map((p) => [X(p.season), Y(p.mean)]);
  if (pastPts.length && projPts.length) line([pastPts[pastPts.length - 1], projPts[0]], C.dim, 1.5);
  line(projPts, C.accent, 3);
  for (const [a, b] of pastPts) {
    ctx.beginPath();
    ctx.arc(a, b, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = C.dim;
    ctx.fill();
  }
}

/* ---------------- Trade card ---------------- */

export interface TradeSide {
  name: string;
  org: string | null;
  logo: string | null;
  /** Players this team receives. */
  gets: PlayerDetail[];
}

export interface TradeCardData {
  a: TradeSide;
  b: TradeSide;
  /** Net surplus / next-3 / RoC from team a's side. */
  net: { surplus: number; war3: number; roc: number };
  /** P(team a comes out ahead) on surplus, or null. */
  oddsA: number | null;
}

export async function tradeCard(d: TradeCardData, meta: CardMeta): Promise<HTMLCanvasElement> {
  await document.fonts?.ready;
  const f = fonts();
  const [c, ctx] = canvas();
  header(ctx, f, `${dateLabel(meta.asOf)} · model ${meta.modelVersion}`);

  // Verdict
  const even = Math.abs(d.net.surplus) < 0.5;
  const winner = d.net.surplus >= 0 ? d.a.name : d.b.name;
  const verdict = even ? "Even on surplus value" : `${winner} gain ${money(Math.abs(d.net.surplus)).replace("+", "")} in surplus`;
  text(ctx, verdict, CARD_W / 2, 154, `700 40px ${f.display}`, C.fg, "center", CARD_W - 96);
  const odds =
    d.oddsA == null
      ? ""
      : `${d.a.name} come out ahead in ${Math.round(d.oddsA * 100)}% of simulations · ${d.b.name} ${Math.round((1 - d.oddsA) * 100)}%`;
  text(ctx, odds, CARD_W / 2, 190, `500 17px ${f.sans}`, C.dim, "center", CARD_W - 96);

  const colW = (CARD_W - 96 - 24) / 2;
  const logos = await Promise.all([safeImage(d.a.logo), safeImage(d.b.logo)]);
  const heads = await Promise.all([...d.a.gets, ...d.b.gets].map((p) => safeImage(p.headshot_url)));
  let hi = 0;
  // Size the boxes to the longer side (1-5 rows) and center them in the space.
  const n = Math.max(1, Math.min(5, Math.max(d.a.gets.length, d.b.gets.length)));
  const boxH = 66 + n * 54 + 70;
  const top = 220 + Math.max(0, (380 - boxH) / 2);
  [d.a, d.b].forEach((side, i) => {
    const x0 = 48 + i * (colW + 24);
    ctx.save();
    ctx.translate(0, top - 220);
    roundRect(ctx, x0, 220, colW, boxH, 10, C.elev, C.border);
    let tx = x0 + 22;
    if (logos[i]) {
      ctx.drawImage(logos[i]!, tx, 236, 30, 30);
      tx += 40;
    }
    text(ctx, `${side.name} get`, tx, 259, `700 22px ${f.display}`, C.fg, "left", colW - 80);
    text(ctx, "3-YR", x0 + colW - 150, 259, `600 12px ${f.sans}`, C.mute, "right");
    text(ctx, "SURPLUS", x0 + colW - 22, 259, `600 12px ${f.sans}`, C.mute, "right");
    const rows = side.gets.slice(0, 5);
    rows.forEach((p, k) => {
      const ry = 286 + k * 54;
      avatar(ctx, heads[hi + k], p.name, x0 + 22, ry, 40, f);
      text(ctx, p.name, x0 + 74, ry + 18, `600 18px ${f.sans}`, C.fg, "left", colW - 260);
      text(ctx, `${p.position} · ${p.org ?? "FA"} · ${fmtWar(p.age)} · ${CONTRACT_LABEL[p.contract_status]}`, x0 + 74, ry + 38, `400 13px ${f.sans}`, C.mute, "left", colW - 260);
      text(ctx, fmtWar(p.war_3yr.mean), x0 + colW - 150, ry + 27, `600 20px ${f.mono}`, C.fg, "right");
      text(ctx, money(p.surplus_m.mean), x0 + colW - 22, ry + 27, `600 20px ${f.mono}`, p.surplus_m.mean >= 0 ? C.pos : C.neg, "right");
    });
    hi += side.gets.length;
    if (side.gets.length > 5) text(ctx, `+${side.gets.length - 5} more`, x0 + colW - 22, 246, `400 13px ${f.sans}`, C.mute, "right");
    const t3 = side.gets.reduce((a, p) => a + p.war_3yr.mean, 0);
    const ts = side.gets.reduce((a, p) => a + p.surplus_m.mean, 0);
    const ty = 220 + boxH - 44;
    ctx.fillStyle = C.border;
    ctx.fillRect(x0 + 22, ty, colW - 44, 1);
    text(ctx, "Total", x0 + 22, ty + 26, `600 15px ${f.sans}`, C.dim);
    text(ctx, fmtWar(t3), x0 + colW - 150, ty + 26, `700 20px ${f.mono}`, C.fg, "right");
    text(ctx, money(ts), x0 + colW - 22, ty + 26, `700 20px ${f.mono}`, ts >= 0 ? C.pos : C.neg, "right");
    ctx.restore();
  });
  footer(
    ctx,
    f,
    `Expected values at $8M per WAR. Next 3 years: ${d.net.war3 >= 0 ? d.a.name : d.b.name} +${fmtWar(Math.abs(d.net.war3))} WAR · rest of career: ${
      d.net.roc >= 0 ? d.a.name : d.b.name
    } +${fmtWar(Math.abs(d.net.roc))} WAR.`,
  );
  return c;
}

/* ---------------- Export ---------------- */

export function toBlob(c: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error("export failed"))), "image/png"));
}

export async function download(c: HTMLCanvasElement, filename: string) {
  const url = URL.createObjectURL(await toBlob(c));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** Copy the PNG to the clipboard; false where the browser doesn't allow it. */
export async function copy(c: HTMLCanvasElement): Promise<boolean> {
  try {
    const blob = await toBlob(c);
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    return true;
  } catch {
    return false;
  }
}

export const slug = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
