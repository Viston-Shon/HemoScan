import { useEffect, useMemo, useRef, useState } from 'react'
import StepHeader from '../components/StepHeader'
import Button from '../components/Button'
import ErrorBox from '../components/ErrorBox'
import Log from '../components/Log'
import useRunner from '../hooks/useRunner'
import { api } from '../api'
import { STEPS } from '../constants'

export default function UploadStep({ onUploaded }) {
  const meta = STEPS[0]
  const [files, setFiles] = useState([])
  const [over, setOver] = useState(false)
  const [log, setLog] = useState([])
  const { busy, err, run } = useRunner()
  const input = useRef(null)

  const urls = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files])
  useEffect(() => () => urls.forEach(URL.revokeObjectURL), [urls])

  const add = (list) => setFiles((p) => [...p, ...[...list].filter((f) => f.type.startsWith('image/'))].slice(0, 20))
  const remove = (i) => setFiles((p) => p.filter((_, k) => k !== i))

  const go = () => run(async () => {
    setLog([{ k: 'i', t: `▸ Processing ${files.length} image(s)…` }])
    const data = await api.upload(files)
    setLog((l) => [...l, { k: 'k', t: `✓ ${data.images.length} images uploaded` }])
    onUploaded(data)
  })

  return (
    <>
      <StepHeader n={1} art={meta.art} helper={meta.helper} title={<>Upload your <em>blood smear</em> images</>}>
        <Button busy={busy} disabled={!files.length} onClick={go}>Process upload</Button>
        <span className="count">{files.length} image{files.length !== 1 ? 's' : ''} selected</span>
      </StepHeader>

      <div className="body fade-up" style={{ '--i': 4 }}>
        <div className={`drop ${over ? 'over' : ''}`} onClick={() => input.current.click()}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files) }}>
          <input ref={input} type="file" accept="image/*" multiple hidden onChange={(e) => { add(e.target.files); e.target.value = '' }} />
          <strong>Drop smear images here</strong>
          <span>or click to browse · max 20 images</span>
        </div>
        {!!files.length && (
          <div className="thumbs">
            {files.map((f, i) => (
              <div className="thumb" key={f.name + i}>
                <img src={urls[i]} alt="" />
                <span className="tname">{f.name}</span>
                <button className="trem" onClick={() => remove(i)} aria-label="Remove">×</button>
              </div>
            ))}
          </div>
        )}
        <ErrorBox message={err} />
        <Log lines={log} />
      </div>
    </>
  )
}
