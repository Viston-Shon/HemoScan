// ── STEP DEFINITIONS ─────────────────────────────────────────────
export const STEPS = [
  { n: 1, label: 'Upload',         art: 'upload',     helper: 'Upload up to 20 peripheral blood smear images (JPEG / PNG / BMP / TIFF). Select files or drag and drop, then process the upload.' },
  { n: 2, label: 'Preprocessing',  art: 'preprocess', helper: 'Giemsa-aware background removal keeps purple/mauve RBCs intact. Tune each operation and compare before / after.' },
  { n: 3, label: 'Segmentation',   art: 'segment',    helper: 'Local-maxima watershed (scikit-image) separates touching or overlapping cells. Feature vectors are computed for the classifier.' },
  { n: 4, label: 'Classification', art: 'classify',   helper: 'MobileNetV3Large (Chula-RBC-12, 80.81% val accuracy) classifies every cell crop into a morphology type with a confidence score.' },
  { n: 5, label: 'Report',         art: 'report',     helper: 'Generate a clinical pathology report for a specific smear. Patient details are optional.' },
]

// ── CELL TYPE COLOURS (must match backend annotation colours) ────
export const TCOLORS = {
  Normocytic: '#00C800', Microcytic: '#FFA500', Macrocytic: '#00A5FF',
  Hypochromic: '#FFD700', Spherocyte: '#FF0000', Schistocyte: '#800080',
  Elliptocyte: '#00FFFF', 'Tear Drop': '#008080', 'Target Cell': '#FF8000',
  'Mixed/Unclassified': '#888888',
}
