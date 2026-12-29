import { useState } from 'react'
import StepHeader from '../components/StepHeader'
import Button from '../components/Button'
import ImageTabs from '../components/ImageTabs'
import ErrorBox from '../components/ErrorBox'
import useRunner from '../hooks/useRunner'
import { api } from '../api'
import { STEPS, TCOLORS } from '../constants'

const FIELDS = [['name', 'Patient name'], ['age', 'Age'], ['sex', 'Sex'], ['id', 'Lab / MRN'], ['clinician', 'Clinician'], ['notes', 'Clinical notes']]

function Report({ r }) {
  const td = r.type_distribution || {}, tot = r.specimen?.total_rbc_counted || 1
  const badge = r.severity === 'Normal' ? '#1A7A4A' : r.severity === 'Mild' ? '#C97700' : '#E63329'
  return (
    <div className="med" id="printableReport">
      <div className="med-header">
        <div><div className="med-title">HEMOSCAN Pathology</div><div className="med-sub">Automated AI Peripheral Smear Analysis · MobileNetV3Large</div></div>
        <div className="med-meta"><b>Report ID:</b> {r.report_id}<br /><b>Date:</b> {r.generated_at}<br /><b>Model:</b> {r.specimen?.classifier}</div>
      </div>
      <div className="med-grid">
        <div><b>Patient Name:</b> {r.patient?.name}</div><div><b>Specimen:</b> {r.specimen?.type} ({r.specimen?.stain})</div>
        <div><b>Patient ID:</b> {r.patient?.id}</div><div><b>Total RBCs classified:</b> {r.specimen?.total_rbc_counted}</div>
      </div>
      <h4>Clinical impression</h4>
      <div className="med-impr"><div className="med-dx">{r.clinical_impression}</div><span className="med-badge" style={{ background: badge }}>{r.severity}</span><div className="med-st">{r.anaemia_subtype}</div></div>
      <h4>AI model performance</h4>
      <table className="med-tbl"><tbody>
        <tr><td>Mean classification confidence</td><td>{r.model_performance?.mean_confidence_pct}%</td></tr>
        <tr><td>Total cells classified</td><td>{r.specimen?.total_rbc_counted}</td></tr>
        <tr><td>Classifier model</td><td>{r.specimen?.classifier}</td></tr>
      </tbody></table>
      <h4>Type distribution</h4>
      {Object.entries(td).sort((a, b) => b[1] - a[1]).map(([t, n]) => {
        const p = ((n / tot) * 100).toFixed(1), col = TCOLORS[t] || '#888'
        return <div className="dbar" key={t}><div className="dbar-l"><span style={{ color: col }}>{t}</span><span>{n} ({p}%)</span></div><div className="dbar-t"><div className="dbar-f" style={{ width: p + '%', background: col }} /></div></div>
      })}
      <h4>AI findings</h4><ul>{(r.findings || []).map((f, i) => <li key={i}>{f}</li>)}</ul>
      <h4>Recommendations</h4><ul>{(r.recommendations || []).map((f, i) => <li key={i}>{f}</li>)}</ul>
      <div className="med-foot"><div><div className="sig" /><b>Digital Analysis Engine</b><br /><small>HemaScope v3 · AI Pipeline · MobileNetV3Large (80.81%)</small></div></div>
    </div>
  )
}

export default function ReportStep({ session, activeId, setActiveId, cls }) {
  const meta = STEPS[4]
  const [pt, setPt] = useState({ name: '', age: '', sex: '', id: '', clinician: '', notes: '' })
  const [rep, setRep] = useState(null)
  const { busy, err, run } = useRunner()

  const gen = () => run(async () => {
    const patient = { name: pt.name || 'Not Specified', age: pt.age || '—', sex: pt.sex, id: pt.id || 'N/A', clinician: pt.clinician || '—', notes: pt.notes || '—' }
    setRep(await api.report(session.id, activeId, patient))
  })

  return (
    <>
      <StepHeader n={5} art={meta.art} helper={meta.helper} title={<>Turn the findings into a <em>clinical report</em></>}>
        <Button busy={busy} disabled={!cls[activeId]} onClick={gen}>Generate report</Button>
        <Button variant="outline" arrow={false} onClick={() => window.print()}>Print / save PDF</Button>
      </StepHeader>
      <div className="body">
        <ImageTabs images={session.images} activeId={activeId} onSelect={(id) => { setActiveId(id); setRep(null) }} doneIds={Object.keys(cls)} />
        <div className="pform fade-up" style={{ '--i': 4 }}>
          {FIELDS.map(([k, label]) => (
            <label key={k}><span>{label}</span>
              {k === 'sex'
                ? <select value={pt.sex} onChange={(e) => setPt({ ...pt, sex: e.target.value })}><option value="">—</option><option>Male</option><option>Female</option></select>
                : <input value={pt[k]} onChange={(e) => setPt({ ...pt, [k]: e.target.value })} placeholder="—" />}
            </label>
          ))}
        </div>
        <ErrorBox message={err} />
        {rep ? <Report r={rep} /> : <div className="empty">Select an image and generate the report</div>}
      </div>
    </>
  )
}
