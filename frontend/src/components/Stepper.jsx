import { STEPS } from '../constants'

// Vertical progress rail: filled = reached, ringed = current, blue line -> red line fills downward.
export default function Stepper({ step, reached, onGo }) {
  return (
    <aside className="rail" aria-label="Progress">
      {STEPS.map((s, i) => (
        <div className="rail-item" key={s.n}>
          <button
            className={`node ${s.n <= reached ? 'on' : ''} ${s.n === step ? 'cur' : ''}`}
            disabled={s.n > reached}
            onClick={() => onGo(s.n)}
            title={s.label}
          >{s.n}</button>
          {i < STEPS.length - 1 && (
            <div className="seg"><div className="seg-fill" style={{ '--f': s.n < reached ? 1 : 0 }} /></div>
          )}
        </div>
      ))}
    </aside>
  )
}
