const EVIDENCE_LABELS = {
  extracted_verified: "Copied from source, checked",
  calculated: "Calculated from the counts",
  chart_derived: "Read from a chart",
  source_reported: "Reported by the study",
  projection: "The study's projection",
  uncertainty: "Open question",
};

const VALUE_LABELS = {
  observed: "Recorded",
  reported_aggregate: "Summary from the source",
  chart_derived: "Read from a chart",
  forecast: "The study's forecast",
  mixed: "Mixed",
};

/** Evidence type, with the bundle's own definition as a tooltip. */
export function EvidenceBadge({ type, definitions }) {
  return (
    <span className={`badge badge-evidence badge-${type}`} title={definitions?.evidence_types?.[type]}>
      {EVIDENCE_LABELS[type] ?? type}
    </span>
  );
}

export function ConfidenceBadge({ level, definitions }) {
  return (
    <span className={`badge badge-confidence badge-${level}`} title={definitions?.confidence?.[level]}>
      {level} confidence
    </span>
  );
}

export function ValueTypeBadge({ type, definitions }) {
  return (
    <span className={`badge badge-value badge-${type}`} title={definitions?.value_types?.[type]}>
      {VALUE_LABELS[type] ?? type}
    </span>
  );
}

export { EVIDENCE_LABELS };
