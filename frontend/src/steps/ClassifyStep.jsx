import StepHeader from '../components/StepHeader'
import Button from '../components/Button'
import ImageTabs from '../components/ImageTabs'
import ErrorBox from '../components/ErrorBox'
import useRunner from '../hooks/useRunner'
import { api } from '../api'
import { STEPS, TCOLORS } from '../constants'

export default function ClassifyStep({ session, activeId, setActiveId, cls, onResult, onDone }) {
  const meta = STEPS[3]
  const { busy, err, run } = useRunner()
  const r = cls[activeId]

  const classifyAll = () => run(async () => {
    let ok = 0
    for (const im of session.images) { onResult(im.id, await api.classify(session.id, im.id)); ok++ }
    if (ok) onDone()
  })

  const confs = (r?.cells || []).map((c) => c.confidence).filter((v) => v != null)
  const mean = confs.length ? (confs.reduce((a, b) => a + b, 0) / confs.length).toFixed(1) : '—'
  const tot = r?.total_cells || 1

  return (
    <>
      <StepHeader n={4} art={meta.art} helper={meta.helper} title={<>Let the model name <em>each cell</em></>}>
        <Button busy={busy} onClick={classifyAll}>Classify all</Button>
      </StepHeader>
      <div className="body">
        <ImageTabs images={session.images} activeId={activeId} onSelect={setActiveId} doneIds={Object.keys(cls)} />
        <div className="legend">{Object.entries(TCOLORS).map(([t, c]) => <span key={t}><i style={{ background: c }} />{t}</span>)}</div>
        <ErrorBox message={err} />
        {r ? (
          <div key={activeId} className="fade-up" style={{ '--i': 0 }}>
            <div className="split">
              <figure className="big"><figcaption>Classified morphology</figcaption><img src={r.classified_image} alt="" /></figure>
              <div>
                <div className="eyebrow">Type distribution</div>
                {Object.entries(r.type_distribution || {}).sort((a, b) => b[1] - a[1]).map(([t, n]) => {
                  const pct = ((n / tot) * 100).toFixed(1), col = TCOLORS[t] || '#888'
                  return (
                    <div className="dbar" key={t}>
                      <div className="dbar-l"><span style={{ color: col }}>{t}</span><span>{n} — {pct}%</span></div>
                      <div className="dbar-t"><div className="dbar-f" style={{ width: pct + '%', background: col }} /></div>
                    </div>
                  )
                })}
                <div className="stats"><div><b>{r.total_cells}</b><span>Cells classified</span></div><div><b>{mean}<small>%</small></b><span>Mean confidence</span></div></div>
              </div>
            </div>
            <div className="eyebrow">Per-cell results <em>{r.total_cells} cells</em></div>
            <div className="tbl-wrap"><table className="tbl"><thead><tr>
              {['#', 'Predicted type', 'Confidence', 'Circ.', 'Solidity', 'Aspect', 'Pallor', 'C.peak'].map((h) => <th key={h}>{h}</th>)}
            </tr></thead><tbody>
              {r.cells.slice(0, 120).map((c) => {
                const col = TCOLORS[c.cell_type] || '#888', cf = c.confidence
                return (
                  <tr key={c.id}><td className="mut">{c.id}</td>
                    <td><span className="ctag" style={{ background: col + '22', color: col, borderColor: col + '66' }}>{c.cell_type}</span></td>
                    <td><span className={`conf ${cf >= 75 ? 'hi' : cf >= 50 ? 'mid' : 'lo'}`}>{cf}%</span></td>
                    <td>{c.circularity}</td><td>{c.solidity}</td><td>{c.aspect_ratio}</td><td>{c.pallor_ratio}</td><td>{c.central_peak ? 'Yes' : 'No'}</td></tr>
                )
              })}
            </tbody></table></div>
          </div>
        ) : <div className="empty">Run classification to see annotated output</div>}
      </div>
    </>
  )
}
