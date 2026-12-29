import { useState } from 'react'

// Wraps an async action with busy + visible error state.
// There is NO silent fallback: any backend failure is shown to the user.
export default function useRunner() {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const run = async (fn) => {
    setBusy(true); setErr(null)
    try { return await fn() }
    catch (e) { setErr(e.message || String(e)); return null }
    finally { setBusy(false) }
  }
  return { busy, err, run, clearErr: () => setErr(null) }
}
