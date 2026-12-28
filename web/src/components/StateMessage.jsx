/** Loading, error and empty states share one look. */
export default function StateMessage({ kind = "info", title, children }) {
  return (
    <div className={`state state-${kind}`} role={kind === "error" ? "alert" : "status"}>
      {kind === "loading" && <span className="spinner" aria-hidden="true" />}
      <div>
        <strong>{title}</strong>
        {children && <div className="state-body">{children}</div>}
      </div>
    </div>
  );
}
