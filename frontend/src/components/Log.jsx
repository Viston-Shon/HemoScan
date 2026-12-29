export default function Log({ lines }) {
  if (!lines.length) return null
  return <div className="log">{lines.map((l, i) => <div key={i} className={l.k}>{l.t}</div>)}</div>
}
