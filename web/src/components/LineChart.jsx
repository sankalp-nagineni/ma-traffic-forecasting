import { useMemo, useRef, useState } from "react";

import { formatNumber, niceScale } from "../lib/transform.js";
import { useWidth } from "../lib/useWidth.js";

const MARGIN = { top: 18, right: 18, bottom: 38, left: 66 };

/**
 * A small SVG line chart.
 *  series:  [{ key, label, color, dashed?, points: [{x, y}] }]   y may be null (drawn as a gap)
 *  xDomain: [min, max]; xTicks: [{x, label}]; xFormat(x) -> text for the tooltip
 *  markers: [{x, label}] dashed vertical lines (e.g. school bell times)
 *  bands:   [{from, to, label, tone}] shaded x ranges (e.g. train / validation / test)
 *  yFrom:   where the y axis starts (default 0). Use only when the axis labels make the zoom obvious.
 *  showPoints: draw a dot at every measured value (for a few discrete points, e.g. window lengths).
 * Hover, or focus the chart and use the arrow keys, to read exact values.
 */
export default function LineChart({
  series, xDomain, xTicks, xFormat, yFormat = (v) => formatNumber(v), yLabel, markers = [], bands = [],
  height = 320, ariaLabel, markerSnap = 0, yFrom = 0, showPoints = false,
}) {
  const [containerRef, width] = useWidth(720);
  const svgRef = useRef(null);
  const [active, setActive] = useState(null);       // index into xs

  const innerW = Math.max(width - MARGIN.left - MARGIN.right, 10);
  const innerH = height - MARGIN.top - MARGIN.bottom;
  const [x0, x1] = xDomain;

  const { xs, lookup, scale } = useMemo(() => {
    const all = new Set();
    const maps = series.map((s) => {
      const m = new Map();
      for (const p of s.points) {
        all.add(p.x);
        m.set(p.x, p.y);
      }
      return m;
    });
    const values = series.flatMap((s) => s.points.map((p) => p.y)).filter((y) => y !== null);
    return { xs: [...all].sort((a, b) => a - b), lookup: maps, scale: niceScale(Math.max(0, ...values) - yFrom) };
  }, [series, yFrom]);

  const sx = (x) => MARGIN.left + ((x - x0) / (x1 - x0 || 1)) * innerW;
  const yMax = scale.top;
  const sy = (y) => MARGIN.top + innerH - ((y - yFrom) / yMax) * innerH;
  const yTicks = Array.from({ length: Math.round(scale.top / scale.step) + 1 }, (_, i) => yFrom + i * scale.step);

  // One SVG path per series; a null value ends the current line segment.
  const paths = series.map((s) => {
    let d = "";
    let penDown = false;
    for (const p of s.points) {
      if (p.y === null) {
        penDown = false;
        continue;
      }
      d += `${penDown ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`;
      penDown = true;
    }
    return d;
  });

  function nearestIndex(clientX) {
    const box = svgRef.current.getBoundingClientRect();
    const x = x0 + ((clientX - box.left - MARGIN.left) / innerW) * (x1 - x0);
    let lo = 0;
    let hi = xs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(xs[lo - 1] - x) < Math.abs(xs[lo] - x)) lo -= 1;
    return lo;
  }

  function onKeyDown(event) {
    if (xs.length === 0) return;
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const step = event.key === "ArrowRight" ? 1 : -1;
      setActive((i) => Math.min(xs.length - 1, Math.max(0, (i ?? (step > 0 ? -1 : xs.length)) + step)));
    } else if (event.key === "Escape") setActive(null);
  }

  const activeX = active === null ? null : xs[active];
  const activeMarkers = activeX === null ? [] : markers.filter((m) => Math.abs(m.x - activeX) <= markerSnap);
  const tooltipLeft = activeX === null ? 0 : sx(activeX);
  const hasData = xs.length > 0;

  return (
    <div className="chart" ref={containerRef}>
      <ul className="legend" aria-label="Legend">
        {series.map((s) => (
          <li key={s.key}>
            <svg width="22" height="10" aria-hidden="true">
              <line x1="1" x2="21" y1="5" y2="5" style={{ stroke: s.color }} strokeWidth="3" strokeDasharray={s.dashed ? "5 3" : undefined} />
            </svg>
            {s.label}
          </li>
        ))}
      </ul>
      <div className="chart-frame">
        <svg
          ref={svgRef}
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          tabIndex={hasData ? 0 : -1}
          onPointerMove={(e) => hasData && setActive(nearestIndex(e.clientX))}
          onPointerLeave={() => setActive(null)}
          onKeyDown={onKeyDown}
          onBlur={() => setActive(null)}
        >
          {bands.map((b) => (
            <g key={b.label}>
              <rect x={sx(b.from)} y={MARGIN.top} width={Math.max(sx(b.to) - sx(b.from), 0)} height={innerH} className={`band band-${b.tone}`} />
              <text x={sx(b.from) + 6} y={MARGIN.top + 14} className="band-label">{b.label}</text>
            </g>
          ))}
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={MARGIN.left} x2={MARGIN.left + innerW} y1={sy(t)} y2={sy(t)} className="grid" />
              <text x={MARGIN.left - 8} y={sy(t)} dy="0.32em" textAnchor="end" className="tick">{yFormat(t)}</text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={t.x} x={sx(t.x)} y={MARGIN.top + innerH + 22} textAnchor="middle" className="tick">{t.label}</text>
          ))}
          <text transform={`translate(14 ${MARGIN.top + innerH / 2}) rotate(-90)`} textAnchor="middle" className="axis-label">{yLabel}</text>
          {markers.map((m) => (
            <line key={m.x + m.label} x1={sx(m.x)} x2={sx(m.x)} y1={MARGIN.top} y2={MARGIN.top + innerH} className="marker" />
          ))}
          {series.map((s, i) => (
            <path key={s.key} d={paths[i]} fill="none" style={{ stroke: s.color }} strokeWidth="2"
              strokeDasharray={s.dashed ? "6 4" : undefined} strokeLinejoin="round" />
          ))}
          {showPoints && series.map((s) => s.points.filter((p) => p.y !== null).map((p) => (
            <circle key={`${s.key}-${p.x}`} cx={sx(p.x)} cy={sy(p.y)} r="3.5"
              style={{ fill: s.dashed ? "var(--surface)" : s.color, stroke: s.color }} strokeWidth="2" />
          )))}
          {activeX !== null && (
            <g>
              <line x1={sx(activeX)} x2={sx(activeX)} y1={MARGIN.top} y2={MARGIN.top + innerH} className="cursor" />
              {series.map((s, i) => {
                const y = lookup[i].get(activeX);
                return y === undefined || y === null ? null : (
                  <circle key={s.key} cx={sx(activeX)} cy={sy(y)} r="4" style={{ fill: s.color, stroke: "var(--surface)" }} strokeWidth="1.5" />
                );
              })}
            </g>
          )}
        </svg>
        {activeX !== null && (
          <div className="tooltip" style={{ left: Math.min(Math.max(tooltipLeft, 90), width - 90) }} role="status">
            <strong>{xFormat(activeX)}</strong>
            {series.map((s, i) => {
              const y = lookup[i].get(activeX);
              return (
                <div key={s.key} className="tooltip-row">
                  <span className="swatch" style={{ background: s.color }} />
                  <span>{s.label}</span>
                  <span className="tooltip-value">{y === undefined ? "–" : y === null ? "no data" : yFormat(y)}</span>
                </div>
              );
            })}
            {activeMarkers.map((m) => <div key={m.label} className="tooltip-marker">{m.label}</div>)}
          </div>
        )}
        {!hasData && <div className="chart-empty">No data for this selection.</div>}
      </div>
    </div>
  );
}
