import { STEPS } from '../constants'

// Top bar: wordmark, step links, live session stats.
export default function TopNav({ step, reached, onGo, stats }) {
  return (
    <header className="nav">
      <div className="wordmark">HEMOSCAN<span>.</span></div>
      <nav className="nav-links">
        {STEPS.map((s) => (
          <button key={s.n} disabled={s.n > reached} className={s.n === step ? 'on' : ''} onClick={() => onGo(s.n)}>
            {s.label}
          </button>
        ))}
      </nav>
      <div className="nav-stats">
        <div><b>{stats.images}</b>Images</div>
        <div><b>{stats.cells}</b>Cells</div>
        <div><b>{stats.conf}</b>Avg conf</div>
        <div><b>{stats.session}</b>Session</div>
      </div>
    </header>
  )
}
