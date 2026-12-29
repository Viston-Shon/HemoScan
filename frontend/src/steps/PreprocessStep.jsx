import { useState } from 'react'
import StepHeader from '../components/StepHeader'
import Button from '../components/Button'
import ImageTabs from '../components/ImageTabs'
import ErrorBox from '../components/ErrorBox'
import Log from '../components/Log'
import useRunner from '../hooks/useRunner'
import { api } from '../api'
import { STEPS } from '../constants'

const DEFAULTS = { noise_removal: true, noise_strength: 5, sharpen: true, brightness_fix: true, contrast: 1.15, brightness: 5, background_removal: true }

const Toggle = ({ checked, onChange }) => (
  <label className="tog"><input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} /><span className="tog-t"><span className="tog-k" /></span></label>
)
const Slider = ({ label, value, fmt = (v) => v, ...p }) => (
  <div className="srow"><label><span>{label}</span><b>{fmt(value)}</b></label><input type="range" value={value} {...p} /></div>
)

export default function PreprocessStep({ session, activeId, setActiveId, pre, onResult, onDone }) {
  const meta = STEPS[1]
  const [p, setP] = useState(DEFAULTS)
  const [pos, setPos] = useState(50)
  const [log, setLog] = useState([])
  const { busy, err, run } = useRunner()
  const set = (k) => (v) => setP((s) => ({ ...s, [k]: v }))
  const cur = session.images.find((i) => i.id === activeId)
  const res = pre[activeId]

  const process = (imgs) => run(async () => {
    let ok = 0
    for (const im of imgs) {
      setLog((l) => [...l, { k: 'i', t: `▸ ${im.name}` }])
      const d = await api.preprocess(session.id, im.id, p)
      onResult(im.id, d); ok++
      setLog((l) => [...l, { k: 'k', t: `✓ ${im.name} — ${d.steps?.length || 0} ops applied` }])
    }
    if (ok) onDone()
  })

  return (
    <>
      <StepHeader n={2} art={meta.art} helper={meta.helper} title={<>Clean up the <em>smear</em> before analysis</>}>
        <Button busy={busy} onClick={() => process(session.images)}>Process all</Button>
        <Button busy={busy} variant="outline" arrow={false} onClick={() => cur && process([cur])}>Preview selected</Button>
      </StepHeader>

      <div className="body">
        <ImageTabs images={session.images} activeId={activeId} onSelect={setActiveId} doneIds={Object.keys(pre)} />
        <div className="two fade-up" style={{ '--i': 4 }}>
          <div className="params">
            <div className="prow"><div><h3>Background removal</h3><p>Removes pale background (L&gt;218 in LAB) while keeping mauve RBCs.</p></div><Toggle checked={p.background_removal} onChange={set('background_removal')} /></div>
            <div className="prow"><div><h3>Noise removal</h3><p>Non-local means denoising without blurring cell edges.</p>
              <Slider label="Strength" value={p.noise_strength} min="3" max="12" step="1" onChange={(e) => set('noise_strength')(+e.target.value)} /></div>
              <Toggle checked={p.noise_removal} onChange={set('noise_removal')} /></div>
            <div className="prow"><div><h3>Brightness / contrast</h3><p>Linear gain and offset.</p>
              <Slider label="Contrast α" value={p.contrast} fmt={(v) => v.toFixed(2) + '×'} min="0.8" max="1.8" step="0.05" onChange={(e) => set('contrast')(+e.target.value)} />
              <Slider label="Brightness β" value={p.brightness} fmt={(v) => (v > 0 ? '+' : '') + v} min="-40" max="60" step="5" onChange={(e) => set('brightness')(+e.target.value)} /></div>
              <Toggle checked={p.brightness_fix} onChange={set('brightness_fix')} /></div>
            <div className="prow"><div><h3>Sharpen</h3><p>Gaussian unsharp mask for crisper RBC membranes.</p></div><Toggle checked={p.sharpen} onChange={set('sharpen')} /></div>
          </div>

          <div>
            <div className="eyebrow">Before / after</div>
            <div className="compare">
              <img src={res ? res.processed : cur?.thumbnail} alt="processed" />
              {res && <img className="orig" src={cur?.thumbnail} alt="original" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} />}
              {res && <div className="divider" style={{ left: `${pos}%` }}><i>◀ ▶</i></div>}
              {res && <input className="cmp-range" type="range" min="0" max="100" value={pos} onChange={(e) => setPos(+e.target.value)} aria-label="Compare" />}
              {res && <><span className="pill l">Original</span><span className="pill r">Processed</span></>}
            </div>
            {res && <Log lines={res.steps.map((t) => ({ k: 'k', t: '✓ ' + t }))} />}
          </div>
        </div>
        <ErrorBox message={err} />
        <Log lines={log} />
      </div>
    </>
  )
}
