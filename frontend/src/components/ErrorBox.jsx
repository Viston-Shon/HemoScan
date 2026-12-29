export default function ErrorBox({ message }) {
  if (!message) return null
  return <div className="errbox fade-up" style={{ '--i': 0 }}><b>Backend error</b>{message}</div>
}
