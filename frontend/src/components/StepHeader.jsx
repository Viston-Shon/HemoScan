import Illustration from './Illustration'

// "Step N" label + serif question + helper text + actions on the left, illustration on the right.
export default function StepHeader({ n, title, helper, art, children }) {
  const d = (i) => ({ '--i': i })
  return (
    <section className="head">
      <div className="head-text">
        <div className="step-label fade-up" style={d(0)}>Step {n}</div>
        <h1 className="q fade-up" style={d(1)}>{title}</h1>
        <p className="helper fade-up" style={d(2)}>{helper}</p>
        {children && <div className="head-actions fade-up" style={d(3)}>{children}</div>}
      </div>
      <div className="head-art fade-up" style={d(2)}><Illustration kind={art} /></div>
    </section>
  )
}
