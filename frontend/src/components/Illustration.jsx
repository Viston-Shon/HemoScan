// Flat two-tone spot illustrations (inline SVG), red/blush palette.
const R = '#E63329', L1 = '#FBE3E0', L2 = '#F4B8B2', INK = '#2B2B2B'

const Sparkles = () => (
  <g stroke={L2} strokeWidth="2" strokeLinecap="round" fill={L2}>
    <path d="M40 40v10M35 45h10" /><path d="M262 58v8M258 62h8" /><path d="M252 198v8M248 202h8" />
    <circle cx="58" cy="190" r="3" stroke="none" /><circle cx="228" cy="38" r="2.5" stroke="none" />
  </g>
)
const Blob = () => <circle cx="150" cy="120" r="108" fill={L1} opacity=".65" />
const Cell = ({ x, y, r = 16, dash }) => (
  <g>
    <circle cx={x} cy={y} r={r} fill={L2} stroke={R} strokeWidth="2" strokeDasharray={dash} />
    <circle cx={x} cy={y} r={r * 0.4} fill="#fff" opacity=".9" />
  </g>
)

const ART = {
  upload: (
    <>
      <g transform="rotate(-8 150 125)">
        <rect x="64" y="86" width="172" height="86" rx="8" fill="#fff" stroke={L2} strokeWidth="3" />
        <Cell x={104} y={129} /><Cell x={146} y={117} r={13} /><Cell x={186} y={138} r={15} />
        <rect x="64" y="86" width="26" height="86" rx="8" fill={L1} />
      </g>
      <circle cx="222" cy="72" r="28" fill={R} />
      <path d="M222 86V60M211 71l11-11 11 11" stroke="#fff" strokeWidth="4" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
  preprocess: (
    <>
      <rect x="70" y="60" width="160" height="116" rx="10" fill="#fff" stroke={L2} strokeWidth="3" />
      <g strokeLinecap="round" strokeWidth="4">
        <path d="M96 94h108" stroke={L2} /><path d="M96 94h56" stroke={R} />
        <path d="M96 118h108" stroke={L2} /><path d="M96 118h82" stroke={R} />
        <path d="M96 142h108" stroke={L2} /><path d="M96 142h38" stroke={R} />
      </g>
      <circle cx="152" cy="94" r="8" fill="#fff" stroke={R} strokeWidth="3" />
      <circle cx="178" cy="118" r="8" fill="#fff" stroke={R} strokeWidth="3" />
      <circle cx="134" cy="142" r="8" fill="#fff" stroke={R} strokeWidth="3" />
      <path d="M226 44l5 11 11 5-11 5-5 11-5-11-11-5 11-5z" fill={R} />
    </>
  ),
  segment: (
    <>
      <Cell x={118} y={104} r={26} dash="5 4" /><Cell x={170} y={96} r={22} dash="5 4" />
      <Cell x={150} y={146} r={28} dash="5 4" /><Cell x={202} y={140} r={20} dash="5 4" /><Cell x={104} y={158} r={18} dash="5 4" />
      <path d="M60 176h40M60 176v-30" stroke={R} strokeWidth="3" fill="none" strokeLinecap="round" />
      <path d="M240 70h-40M240 70v30" stroke={R} strokeWidth="3" fill="none" strokeLinecap="round" />
    </>
  ),
  classify: (
    <>
      <Cell x={112} y={96} r={18} /><Cell x={186} y={82} r={14} /><Cell x={104} y={150} r={15} />
      <circle cx="158" cy="124" r="42" fill="#fff" fillOpacity=".7" stroke={R} strokeWidth="6" />
      <path d="M188 154l36 36" stroke={INK} strokeWidth="9" strokeLinecap="round" />
      <Cell x={158} y={124} r={20} />
      <rect x="196" y="58" width="52" height="20" rx="10" fill={R} /><path d="M208 68h28" stroke="#fff" strokeWidth="3" strokeLinecap="round" />
      <rect x="56" y="178" width="46" height="18" rx="9" fill={L2} /><path d="M66 187h26" stroke="#fff" strokeWidth="3" strokeLinecap="round" />
    </>
  ),
  report: (
    <>
      <rect x="86" y="46" width="128" height="156" rx="10" fill="#fff" stroke={L2} strokeWidth="3" />
      <rect x="122" y="36" width="56" height="20" rx="8" fill={R} />
      <g stroke={L2} strokeWidth="4" strokeLinecap="round"><path d="M106 90h88" /><path d="M106 112h88" /><path d="M106 134h58" /></g>
      <path d="M150 150c-10-8-16-13-16-19a8 8 0 0 1 16-2 8 8 0 0 1 16 2c0 6-6 11-16 19z" transform="translate(0 12)" fill={R} />
      <circle cx="214" cy="170" r="26" fill={R} />
      <path d="M202 170l9 9 16-18" stroke="#fff" strokeWidth="4.5" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
}

export default function Illustration({ kind }) {
  return (
    <svg className="illu" viewBox="0 0 300 240" role="img" aria-hidden="true">
      <Blob />
      <Sparkles />
      {ART[kind]}
    </svg>
  )
}
