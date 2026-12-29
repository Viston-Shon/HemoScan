// Primary / outline button with spinner and thin arrow.
export default function Button({ children, busy, variant = 'primary', arrow = true, ...rest }) {
  return (
    <button className={`btn ${variant}`} disabled={busy || rest.disabled} {...rest}>
      {busy && <span className="spin" />}
      <span>{children}</span>
      {arrow && <svg width="18" height="10" viewBox="0 0 18 10" fill="none"><path d="M0 5h16M12 1l4 4-4 4" stroke="currentColor" strokeWidth="1.3" /></svg>}
    </button>
  )
}
