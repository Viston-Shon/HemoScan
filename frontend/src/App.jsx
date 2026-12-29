import { useState } from 'react'
import TopNav from './components/TopNav'
import Stepper from './components/Stepper'
import UploadStep from './steps/UploadStep'
import PreprocessStep from './steps/PreprocessStep'
import SegmentStep from './steps/SegmentStep'
import ClassifyStep from './steps/ClassifyStep'
import ReportStep from './steps/ReportStep'

export default function App() {
  const [step, setStep] = useState(1)
  const [reached, setReached] = useState(1)
  const [session, setSession] = useState({ id: null, images: [] })
  const [activeId, setActiveId] = useState(null)
  const [pre, setPre] = useState({})
  const [seg, setSeg] = useState({})
  const [cls, setCls] = useState({})

  const put = (setter) => (id, data) => setter((p) => ({ ...p, [id]: data }))
  // Finishing a step unlocks the next one and moves there.
  const advance = (n) => { setReached((r) => Math.max(r, n)); setStep(n) }

  const cells = Object.values(seg).reduce((a, r) => a + (r.cell_count || 0), 0)
  const confs = Object.values(cls).flatMap((r) => (r.cells || []).map((c) => c.confidence).filter((v) => v != null))
  const stats = {
    images: session.images.length,
    cells: cells || '—',
    conf: confs.length ? (confs.reduce((a, b) => a + b, 0) / confs.length).toFixed(1) + '%' : '—',
    session: session.id ? session.id.slice(0, 8).toUpperCase() : '—',
  }
  const shared = { session, activeId, setActiveId }

  return (
    <>
      <TopNav step={step} reached={reached} onGo={setStep} stats={stats} />
      <div className="shell">
        <Stepper step={step} reached={reached} onGo={setStep} />
        <main className="stage" key={step}>
          {step === 1 && <UploadStep onUploaded={(d) => { setSession({ id: d.session_id, images: d.images }); setActiveId(d.images[0]?.id); advance(2) }} />}
          {step === 2 && <PreprocessStep {...shared} pre={pre} onResult={put(setPre)} onDone={() => setReached((r) => Math.max(r, 3))} />}
          {step === 3 && <SegmentStep {...shared} seg={seg} onResult={put(setSeg)} onDone={() => setReached((r) => Math.max(r, 4))} />}
          {step === 4 && <ClassifyStep {...shared} cls={cls} onResult={put(setCls)} onDone={() => setReached((r) => Math.max(r, 5))} />}
          {step === 5 && <ReportStep {...shared} cls={cls} />}
        </main>
      </div>
    </>
  )
}
