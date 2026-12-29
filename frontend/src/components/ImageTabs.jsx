// Text tabs for choosing which uploaded smear is shown.
export default function ImageTabs({ images, activeId, onSelect, doneIds = [] }) {
  if (!images.length) return null
  return (
    <div className="tabs">
      {images.map((im) => (
        <button key={im.id} className={`${im.id === activeId ? 'on' : ''} ${doneIds.includes(im.id) ? 'done' : ''}`} onClick={() => onSelect(im.id)}>
          {im.name.length > 22 ? im.name.slice(0, 20) + '…' : im.name}
        </button>
      ))}
    </div>
  )
}
