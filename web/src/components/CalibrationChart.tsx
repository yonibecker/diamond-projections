/** Projected vs realized scatter with a y = x reference line (track record). */
export interface CalibrationPoint {
  as_of: number;
  n: number;
  projected: number;
  realized: number;
}

const W = 340;
const H = 300;
const PAD = { l: 40, r: 12, t: 12, b: 36 };

export function CalibrationChart({ title, points }: { title: string; points: CalibrationPoint[] }) {
  const max = Math.ceil(Math.max(1, ...points.flatMap((p) => [p.projected, p.realized])) / 2) * 2;
  const min = Math.min(0, Math.floor(Math.min(...points.flatMap((p) => [p.projected, p.realized]))));
  const x = (v: number) => PAD.l + ((v - min) / (max - min)) * (W - PAD.l - PAD.r);
  const y = (v: number) => H - PAD.b - ((v - min) / (max - min)) * (H - PAD.t - PAD.b);
  const step = max > 10 ? 4 : 2;
  const ticks: number[] = [];
  for (let v = 0; v <= max; v += step) ticks.push(v);
  return (
    <figure className="calib">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: projected versus realized 7-season fWAR by group`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="calib-grid-line" />
            <text x={PAD.l - 6} y={y(t) + 4} textAnchor="end" className="calib-tick">
              {t}
            </text>
            <text x={x(t)} y={H - PAD.b + 16} textAnchor="middle" className="calib-tick">
              {t}
            </text>
          </g>
        ))}
        <line x1={x(min)} y1={y(min)} x2={x(max)} y2={y(max)} className="calib-diag" />
        {points.map((p, i) => (
          <circle key={i} cx={x(p.projected)} cy={y(p.realized)} r={4} className="calib-dot">
            <title>
              {`As of ${p.as_of}, ${p.n.toLocaleString()} prospects: projected ${p.projected.toFixed(2)}, realized ${p.realized.toFixed(2)}`}
            </title>
          </circle>
        ))}
        <text x={(PAD.l + W - PAD.r) / 2} y={H - 4} textAnchor="middle" className="calib-axis">
          Projected
        </text>
        <text x={12} y={(PAD.t + H - PAD.b) / 2} textAnchor="middle" className="calib-axis" transform={`rotate(-90 12 ${(PAD.t + H - PAD.b) / 2})`}>
          Realized
        </text>
      </svg>
    </figure>
  );
}
