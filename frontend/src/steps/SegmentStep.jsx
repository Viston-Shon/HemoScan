import StepHeader from '../components/StepHeader'
import Button from '../components/Button'
import ImageTabs from '../components/ImageTabs'
import ErrorBox from '../components/ErrorBox'
import useRunner from '../hooks/useRunner'
import { api } from '../api'
import { STEPS } from '../constants'

export default function SegmentStep({ session, activeId, setActiveId, seg, onResult, onDone }) {
  const meta = STEPS[2]
  const { busy, err, run } = useRunner()
  const r = seg[activeId]

  const segmentAll = () => run(async () => {
    let ok = 0
    for (const im of session.images) { onResult(im.id, await api.segment(session.id, im.id)); ok++ }
    if (ok) onDone()
  })

  return (
    <>
      <StepHeader n={3} art={meta.art} helper={meta.helper} title={<>Separate every <em>touching cell</em></>}>
        <Button busy={busy} onClick={segmentAll}>Segment all</Button>
      </StepHeader>
      <div className="body">
        <ImageTabs images={session.images} activeId={activeId} onSelect={setActiveId} doneIds={Object.keys(seg)} />
        <ErrorBox message={err} />
        {r ? (
          <div key={activeId} className="fade-up" style={{ '--i': 0 }}>
            <div className="trio">
              <figure><figcaption>Preprocessed</figcaption><img src={r.original} alt="" /></figure>
              <figure><figcaption>Watershed map</figcaption><img src={r.watershed} alt="" /></figure>
              <figure><figcaption>Annotated</figcaption><img src={r.segmented} alt="" /></figure>
            </div>
            <div className="stats"><div><b>{r.cell_count}</b><span>Cells detected</span></div></div>
            <div className="eyebrow">Raw segmented features <em>{r.cell_count} cells</em></div>
            <div className="tbl-wrap"><table className="tbl"><thead><tr>
              {['ID', 'Area px²', 'Perim px', 'Major px', 'Minor px', 'Aspect', 'Circ.', 'Solidity', 'Pallor', 'C.peak'].map((h) => <th key={h}>{h}</th>)}
            </tr></thead><tbody>
              {r.cells.slice(0, 120).map((c) => (
                <tr key={c.id}><td className="mut">{c.id}</td><td>{c.area_px?.toFixed(0)}</td><td>{c.perimeter_px?.toFixed(0)}</td><td>{c.major_axis_px}</td><td>{c.minor_axis_px}</td>
                  <td>{c.aspect_ratio}</td><td>{c.circularity}</td><td>{c.solidity}</td><td>{c.pallor_ratio}</td><td>{c.central_peak ? 'Yes' : 'No'}</td></tr>
              ))}
            </tbody></table></div>
          </div>
        ) : <div className="empty">Run segmentation to see results</div>}
      </div>
    </>
  )
}
