import { formatNumber } from "../lib/transform.js";

/**
 * Horizontal bars built from HTML, so labels wrap on small screens and screen readers read plain text.
 *  items: [{ id, label, value, note? }]   onSelect(id) makes each row a button
 */
export default function BarList({ items, unit, selectedId, onSelect, format = (v) => formatNumber(v), color = "var(--series-1)", ariaLabel }) {
  if (items.length === 0) return <p className="empty">No data for this selection.</p>;
  const max = Math.max(...items.map((i) => i.value), 0) || 1;

  return (
    <ul className="barlist" aria-label={ariaLabel}>
      {items.map((item) => {
        const content = (
          <>
            <span className="barlist-label">{item.label}</span>
            <span className="barlist-track" aria-hidden="true">
              <span className="barlist-bar" style={{ width: `${(100 * item.value) / max}%`, background: color }} />
            </span>
            <span className="barlist-value">
              {format(item.value)}
              <span className="visually-hidden"> {unit}</span>
              {item.note && <span className="barlist-note">{item.note}</span>}
            </span>
          </>
        );
        return (
          <li key={item.id ?? item.label}>
            {onSelect ? (
              <button type="button" className={`barlist-row${item.id === selectedId ? " is-selected" : ""}`}
                aria-pressed={item.id === selectedId} onClick={() => onSelect(item.id)}>
                {content}
              </button>
            ) : (
              <div className="barlist-row">{content}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}
