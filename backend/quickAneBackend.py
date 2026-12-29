#!/usr/bin/env python3
"""
HemaScope v3 — RBC Analysis Backend
Steps: Upload → Preprocess → Segment → Classify → Report
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import os, uuid, json, base64, math, time, tempfile, traceback
from pathlib import Path
import numpy as np
import cv2
from skimage import segmentation, measure, morphology, feature, filters
from scipy import ndimage as ndi
import tensorflow as tf
import h5py

# ─────────────────────────────────────────────────────────────────────────────
# DL MODEL
# ─────────────────────────────────────────────────────────────────────────────
_MODEL            = None
_MAP              = None
# Model files are looked up next to this script, then in ../models (repo layout:
# backend/quickAneBackend.py + models/*.h5 + models/rbc_class_map.json)
_HERE = Path(__file__).resolve().parent
def _find_model_file(name):
    for d in (_HERE, _HERE / 'models', _HERE.parent / 'models'):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"'{name}' not found in {_HERE} or {_HERE.parent / 'models'}")
MODEL_FILE = 'rbc_mobilenetv3_hemascope.h5'
MAP_FILE   = 'rbc_class_map.json'


# ── MODEL: ARCHITECTURE + NAME-BASED WEIGHT LOADING ──────────────────────────
# WHY: the .h5 was saved by Keras 3.13. Older Keras 3 releases cannot
# deserialize its saved config ("Only input tensors may be passed as positional
# arguments ... 3.0"), and load_weights() on the whole model mis-orders layers.
# So we rebuild the identical architecture in code and copy each layer's
# weights from the .h5 BY LAYER NAME. No config parsing, no version issues.
def _build_model():
    import keras
    base = keras.applications.MobileNetV3Large(
        input_shape=(96, 96, 3), include_top=False, weights=None,
        include_preprocessing=False, name='MobileNetV3Large')
    inp = keras.Input((96, 96, 3))
    x = base(inp)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.35)(x)
    x = keras.layers.Dense(256, activation='relu', name='dense')(x)
    x = keras.layers.Dropout(0.25)(x)
    out = keras.layers.Dense(11, activation='softmax', name='dense_1')(x)
    return keras.Model(inp, out), base


def _datasets(group):
    found = []
    group.visititems(lambda k, o: found.append((k, o)) if isinstance(o, h5py.Dataset) else None)
    return found


def _load_layer_weights(layers, group):
    n = 0
    for layer in layers:
        if not layer.weights:
            continue
        ds_list = _datasets(group[layer.name])
        vals = []
        for w in layer.weights:
            key = w.path.split('/')[-1]            # kernel / bias / gamma / ...
            match = [o for k, o in ds_list if k.split('/')[-1] == key]
            if len(match) != 1:
                raise RuntimeError(f"Weight '{key}' of layer '{layer.name}' not found uniquely in .h5")
            vals.append(match[0][()])
        layer.set_weights(vals)
        n += 1
    return n


# Input range was derived from the stored BatchNorm statistics of the first
# conv layer (variance ~1.4 -> matches [-1,1] input, not [0,255]).
_MODEL_NEEDS_NORM = True


def _load_dl_model():
    global _MODEL, _MAP
    if _MODEL is not None:
        return _MODEL, _MAP
    model_path = _find_model_file(MODEL_FILE)
    map_path   = _find_model_file(MAP_FILE)

    model, base = _build_model()
    with h5py.File(model_path, 'r') as f:
        mw = f['model_weights']
        n1 = _load_layer_weights(base.layers, mw['MobileNetV3Large'])
        n2 = _load_layer_weights([model.get_layer('dense'), model.get_layer('dense_1')], mw)
    _MODEL = model

    with open(map_path) as f:
        data = json.load(f)
    _MAP = {int(k): v for k, v in data['idx_to_hemascope'].items()}
    print(f"[HemaScope] Model loaded: {n1 + n2} layers | classes={data['num_classes']} | "
          f"val_acc={data.get('val_accuracy_pct', '?')}%")
    return _MODEL, _MAP


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def build_crop(source_img_bgr, cx, cy, crop_size=96):
    """
    Builds a tight centroid-centred crop from the SOURCE (original/raw) image,
    then applies CLAHE only — matching training-time preprocessing.
    We do NOT use the preprocess-pipeline output (denoised/sharpened/brightened)
    because those transforms make abnormal cells look more normal and destroy
    the texture features the model relies on.
    """
    half = crop_size // 2
    H, W = source_img_bgr.shape[:2]
    cx, cy = int(round(cx)), int(round(cy))

    x1 = max(0, cx - half); y1 = max(0, cy - half)
    x2 = min(W, cx + half); y2 = min(H, cy + half)
    crop = source_img_bgr[y1:y2, x1:x2]

    pt = max(0, half - cy);        pb = max(0, (cy + half) - H)
    pl = max(0, half - cx);        pr = max(0, (cx + half) - W)
    if pt or pb or pl or pr:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    crop = crop[:crop_size, :crop_size]
    if crop.shape[0] != crop_size or crop.shape[1] != crop_size:
        crop = cv2.resize(crop, (crop_size, crop_size))

    # CLAHE on L channel only (matches training)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def classify_cell(cell_crop_bgr):
    """
    Runs MobileNetV3Large on a single BGR crop (already CLAHE-enhanced).
    Handles both include_preprocessing=True/False models automatically.
    Uses 4-rotation TTA (test-time augmentation) to reduce variance.
    """
    model, class_map = _load_dl_model()

    rgb = cv2.cvtColor(cell_crop_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (96, 96)).astype(np.float32)

    if _MODEL_NEEDS_NORM:
        img = img / 127.5 - 1.0          # manual [-1, 1] normalisation
    # else: model has built-in Rescaling — send as [0, 255] (already float32)

    variants = np.stack([np.rot90(img, k) for k in range(4)], axis=0)
    probs_all = model.predict(variants, verbose=0)
    probs = probs_all.mean(axis=0)

    top_idx    = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    return class_map.get(top_idx, 'Mixed/Unclassified'), confidence


# ─────────────────────────────────────────────────────────────────────────────
# FLASK
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)


@app.errorhandler(Exception)
def _handle_error(e):
    traceback.print_exc()
    return jsonify({"error": str(e), "type": type(e).__name__}), 500


BASE_TEMP  = Path(tempfile.gettempdir()) / "hemascope_v3"
UPLOAD_DIR = BASE_TEMP / "uploads"
OUTPUT_DIR = BASE_TEMP / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TYPE_COLORS_BGR = {
    "Normocytic":         (0,   200,   0),
    "Microcytic":         (0,   165, 255),
    "Macrocytic":         (255, 165,   0),
    "Hypochromic":        (0,   215, 255),
    "Spherocyte":         (0,     0, 255),
    "Target Cell":        (0,   128, 255),
    "Elliptocyte":        (255, 255,   0),
    "Tear Drop":          (128, 128,   0),
    "Schistocyte":        (128,   0, 128),
    "Mixed/Unclassified": (128, 128, 128),
}


def img_to_b64(img_bgr):
    _, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/upload', methods=['POST'])
def upload_images():
    if 'images' not in request.files:
        return jsonify({"error": "No images provided"}), 400

    files       = request.files.getlist('images')
    session_id  = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir()

    images_info = []
    for i, f in enumerate(files):
        if not f.filename:
            continue
        img_id    = f"img_{i}_{int(time.time())}"
        ext       = Path(f.filename).suffix or '.jpg'
        save_path = session_dir / f"{img_id}{ext}"
        f.save(save_path)

        img   = read_image(save_path)
        thumb = cv2.resize(img, (256, int(256 * img.shape[0] / img.shape[1])))
        images_info.append({
            "id":        img_id,
            "name":      f.filename,
            "thumbnail": img_to_b64(thumb),
            "path":      str(save_path)
        })

    with open(session_dir / "meta.json", "w") as j:
        json.dump(images_info, j)

    return jsonify({"session_id": session_id, "images": images_info})


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — PREPROCESS
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/preprocess', methods=['POST'])
def preprocess_image():
    req = request.json
    sid = req.get('session_id')
    iid = req.get('image_id')
    p   = req.get('params', {})

    meta_path = UPLOAD_DIR / sid / "meta.json"
    if not meta_path.exists():
        return jsonify({"error": "Session not found"}), 404
    meta     = json.loads(meta_path.read_text())
    img_info = next((x for x in meta if x['id'] == iid), None)
    if not img_info:
        return jsonify({"error": "Image not found"}), 404

    img = read_image(img_info['path'])

    # ── Save ORIGINAL before any processing — classify will use this ──
    orig_path = OUTPUT_DIR / f"{sid}_{iid}_orig.jpg"
    cv2.imwrite(str(orig_path), img)

    steps = []

    if p.get('background_removal', True):
        lab      = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        _, bg    = cv2.threshold(lab[:, :, 0], 218, 255, cv2.THRESH_BINARY)
        bg       = cv2.bitwise_not(bg)
        img      = cv2.bitwise_and(img, img, mask=bg)
        img[bg == 0] = [235, 235, 235]
        steps.append("Giemsa background removal")

    if p.get('noise_removal', True):
        s   = p.get('noise_strength', 5)
        img = cv2.fastNlMeansDenoisingColored(img, None, s, s, 7, 21)
        steps.append(f"Denoising (strength {s})")

    if p.get('brightness_fix', True):
        alpha = p.get('contrast', 1.15)
        beta  = p.get('brightness', 5)
        img   = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        steps.append(f"Brightness/Contrast (α={alpha}, β={beta})")

    if p.get('sharpen', True):
        g   = cv2.GaussianBlur(img, (0, 0), 2.0)
        img = cv2.addWeighted(img, 1.5, g, -0.5, 0)
        steps.append("Unsharp mask")

    out_path = OUTPUT_DIR / f"{sid}_{iid}_pre.jpg"
    cv2.imwrite(str(out_path), img)

    return jsonify({
        "original":  img_info['thumbnail'],
        "processed": img_to_b64(img),
        "steps":     steps
    })


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — SEGMENT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/segment', methods=['POST'])
def segment_image():
    req = request.json
    sid = req.get('session_id')
    iid = req.get('image_id')

    pre_path = OUTPUT_DIR / f"{sid}_{iid}_pre.jpg"
    if not pre_path.exists():
        return jsonify({"error": "Preprocessed image not found — run preprocess first"}), 404

    img      = cv2.imread(str(pre_path))
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    green_ch = img[:, :, 1]

    # ── STEP 1: Hard background exclusion ────────────────────────────────────
    # The preprocess step fills background with [235,235,235]. Any pixel
    # with L > 200 in LAB space is background — exclude it BEFORE thresholding
    # so neither the Otsu nor the adaptive pass can accidentally include it.
    L_ch = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    is_background = L_ch > 200   # background is very bright

    # ── STEP 2: Otsu threshold on green channel (cells are darker) ──────────
    global_thresh = filters.threshold_otsu(green_ch)
    binary = (green_ch < global_thresh) & ~is_background

    # ── STEP 3: Fill ONLY small holes (RBC pallor centers ~100-500 px²) ─────
    # DO NOT use ndi.binary_fill_holes — it fills every enclosed region,
    # including the huge background space enclosed by cells near image borders,
    # which produces the giant background blob seen in the watershed map.
    binary = morphology.closing(binary, morphology.disk(2))
    binary = morphology.remove_small_holes(binary, area_threshold=600)
    binary = morphology.remove_small_objects(binary, min_size=120)
    binary = binary & ~is_background   # re-apply exclusion after morphology

    distance        = ndi.distance_transform_edt(binary)
    distance_smooth = ndi.gaussian_filter(distance, sigma=3)

    # Estimate typical cell size — exclude both noise (<150) and the
    # background blob or massive merged clusters (>15000) which would
    # skew the median and make min_distance too large to split real cells
    probe_areas = [p.area for p in measure.regionprops(measure.label(binary)) if 150 < p.area < 15000]
    if probe_areas:
        typical_radius = float(np.sqrt(np.median(probe_areas) / np.pi))
        typical_area   = float(np.median(probe_areas))
    else:
        typical_radius, typical_area = 20.0, 1450.0
    min_dist = int(np.clip(typical_radius * 0.9, 10, 28))

    coords   = feature.peak_local_max(distance_smooth, min_distance=min_dist, labels=binary)
    mask     = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)
    labels     = segmentation.watershed(-distance, markers, mask=binary)

    # Split blobs still much larger than a single cell (tightly touching pairs)
    next_label = int(labels.max()) + 1
    for region in measure.regionprops(labels):
        if region.area < typical_area * 1.8:
            continue
        y0, x0, y1, x1 = region.bbox
        sub_mask   = labels[y0:y1, x0:x1] == region.label
        sub_dist   = ndi.gaussian_filter(ndi.distance_transform_edt(sub_mask), sigma=2)
        sub_coords = feature.peak_local_max(sub_dist, min_distance=max(8, int(typical_radius * 0.7)), labels=sub_mask)
        if len(sub_coords) < 2:
            continue
        sm = np.zeros(sub_dist.shape, dtype=bool)
        sm[tuple(sub_coords.T)] = True
        sub_markers, n_sub = ndi.label(sm)
        sub_labels = segmentation.watershed(-sub_dist, sub_markers, mask=sub_mask)
        for s in range(1, n_sub + 1):
            piece = np.zeros(labels.shape, dtype=bool)
            piece[y0:y1, x0:x1] = sub_labels == s
            if piece.any():
                labels[piece] = next_label; next_label += 1

    # Absorb tiny fragments into touching neighbours (debris cleanup)
    MERGE_BELOW = 350
    MAX_MERGED  = typical_area * 2.4
    areas_map   = {p.label: p.area for p in measure.regionprops(labels)}
    for p in measure.regionprops(labels):
        if p.area >= MERGE_BELOW:
            continue
        rm = labels == p.label
        nbrs = labels[morphology.dilation(rm, morphology.disk(3)) & ~rm]
        nbrs = nbrs[nbrs != 0]
        if not len(nbrs):
            continue
        vals, cnts = np.unique(nbrs, return_counts=True)
        for v in vals[np.argsort(-cnts)]:
            if v in areas_map and areas_map[v] + p.area <= MAX_MERGED:
                labels[rm] = v; areas_map[v] += p.area; break

    cells = []; display_id = 1
    annotated = img.copy()
    water_map = cv2.applyColorMap((labels * 10).astype(np.uint8), cv2.COLORMAP_JET)
    water_map[labels == 0] = [0, 0, 0]

    for prop in measure.regionprops(labels, intensity_image=gray):
        area = prop.area
        if area < 150 or area > 14000:
            continue
        perim  = prop.perimeter
        circ   = (4 * math.pi * area) / (perim ** 2) if perim > 0 else 0
        bbox   = prop.bbox
        h_box  = bbox[2] - bbox[0]; w_box = bbox[3] - bbox[1]
        solidity = area / prop.convex_area if prop.convex_area > 0 else 1.0
        maj = prop.major_axis_length; mn = prop.minor_axis_length
        ar  = maj / mn if mn > 0 else 1.0

        cell_mask = (labels == prop.label).astype(np.uint8)
        y0, x0, y1, x1 = bbox
        roi   = img[y0:y1, x0:x1]
        rmask = cell_mask[y0:y1, x0:x1]
        dist_roi = ndi.distance_transform_edt(rmask); max_d = np.max(dist_roi)
        inner = (dist_roi > max_d * 0.5).astype(np.uint8)
        outer = ((dist_roi <= max_d * 0.5) & (rmask > 0)).astype(np.uint8)
        inner_L = cv2.mean(roi, mask=inner)[0] if inner.any() else 200
        outer_L = cv2.mean(roi, mask=outer)[0] if outer.any() else 150
        pallor  = inner_L / outer_L if outer_L > 5 else 1.0

        cy_i, cx_i = int(prop.centroid[0]), int(prop.centroid[1])
        lab_roi  = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        lcy, lcx = cy_i - y0, cx_i - x0
        center_L = float(lab_roi[lcy, lcx, 0]) if (0 <= lcy < h_box and 0 <= lcx < w_box) else float(inner_L)

        cells.append({
            "id": display_id, "label_id": int(prop.label),
            "area_px": round(float(area), 1), "circularity": round(float(circ), 3),
            "solidity": round(float(solidity), 3), "aspect_ratio": round(float(ar), 3),
            "major_axis_px": round(float(maj), 1), "minor_axis_px": round(float(mn), 1),
            "pallor_ratio": round(float(pallor), 3), "central_peak": bool(center_L < inner_L - 5),
            "cell_type": "Unclassified", "centroid": [cx_i, cy_i],
            "bbox": [int(x0), int(y0), int(w_box), int(h_box)]
        })
        display_id += 1

        contours, _ = cv2.findContours((rmask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cnt[:, 0, 0] += x0; cnt[:, 0, 1] += y0
            cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 1)

    cv2.imwrite(str(OUTPUT_DIR / f"{sid}_{iid}_water.jpg"), water_map)
    cv2.imwrite(str(OUTPUT_DIR / f"{sid}_{iid}_seg.jpg"), annotated)
    with open(OUTPUT_DIR / f"{sid}_{iid}_cells.json", "w") as f:
        json.dump(cells, f)

    return jsonify({
        "original":   img_to_b64(img),
        "watershed":  img_to_b64(water_map),
        "segmented":  img_to_b64(annotated),
        "cell_count": len(cells),
        "cells":      cells
    })


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — CLASSIFY
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/classify', methods=['POST'])
def classify_cells():
    req = request.json
    sid = req.get('session_id')
    iid = req.get('image_id')

    cells_path = OUTPUT_DIR / f"{sid}_{iid}_cells.json"
    if not cells_path.exists():
        return jsonify({"error": "Segmentation data not found — run segment first"}), 404
    cells = json.loads(cells_path.read_text())

    # Use ORIGINAL image for crops — NOT the preprocessed one.
    # The denoise/sharpen/brighten pipeline normalises colour and texture,
    # making microcytic, hypochromic and other abnormal cells resemble
    # normocytic cells before the model ever sees them. Training was done
    # on raw images with CLAHE only, so we must match that here.
    orig_path = OUTPUT_DIR / f"{sid}_{iid}_orig.jpg"
    pre_path  = OUTPUT_DIR / f"{sid}_{iid}_pre.jpg"
    src_path  = orig_path if orig_path.exists() else pre_path
    if not src_path.exists():
        return jsonify({"error": "Source image not found"}), 404
    source_img    = cv2.imread(str(src_path))
    annotated_img = cv2.imread(str(pre_path)) if pre_path.exists() else source_img.copy()

    classified  = []
    type_counts = {}

    for c in cells:
        x0, y0, w, h = c["bbox"]
        cx, cy = c.get("centroid", [x0 + w // 2, y0 + h // 2])
        crop   = build_crop(source_img, cx, cy, crop_size=96)
        ctype, conf = classify_cell(crop)

        type_counts[ctype] = type_counts.get(ctype, 0) + 1
        classified.append({
            "id": c["id"], "cell_type": ctype,
            "confidence": round(conf * 100, 1),
            "circularity": c["circularity"], "solidity": c["solidity"],
            "aspect_ratio": c["aspect_ratio"], "pallor_ratio": c["pallor_ratio"],
            "central_peak": c["central_peak"], "area_px": c["area_px"],
            "bbox": c["bbox"]
        })

        color_bgr = TYPE_COLORS_BGR.get(ctype, (128, 128, 128))
        cv2.rectangle(annotated_img, (x0, y0), (x0 + w, y0 + h), color_bgr, 1)
        cv2.putText(annotated_img, f"{ctype[:4]} {conf*100:.0f}%",
                    (x0, max(y0 - 2, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, color_bgr, 1, cv2.LINE_AA)

    with open(OUTPUT_DIR / f"{sid}_{iid}_classified.json", "w") as f:
        json.dump(classified, f)

    return jsonify({
        "classified_image":  img_to_b64(annotated_img),
        "total_cells":       len(classified),
        "type_distribution": type_counts,
        "cells":             classified
    })


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — REPORT
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/report', methods=['POST'])
def generate_report():
    req = request.json
    sid = req.get('session_id')
    iid = req.get('image_id')
    patient = req.get('patient', {})

    cls_path = OUTPUT_DIR / f"{sid}_{iid}_classified.json"
    if not cls_path.exists():
        return jsonify({"error": "Classification data missing — run classify first"}), 404
    cells = json.loads(cls_path.read_text())

    tot = len(cells) or 1
    td  = {}
    for c in cells:
        td[c['cell_type']] = td.get(c['cell_type'], 0) + 1

    def pct(t): return (td.get(t, 0) / tot) * 100

    findings = [f"{ct}: {n} cells ({pct(ct):.1f}%)" for ct, n in sorted(td.items(), key=lambda x: -x[1])]
    confs    = [c['confidence'] for c in cells if c.get('confidence') is not None]
    mean_conf = round(sum(confs) / len(confs), 1) if confs else 0
    findings.insert(0, f"Model mean confidence: {mean_conf}%.")

    diagnosis = "Mixed Morphology"; severity = "Mild"; subtype = "Review smear with haematologist"
    if   pct("Normocytic")  > 60: diagnosis = "Normocytic Range";                 severity = "Normal";   subtype = "Morphology within normal clinical bounds"
    elif pct("Schistocyte") >  2: diagnosis = "Schistocytosis Pattern";           severity = "Severe";   subtype = "Suspect Microangiopathic Haemolytic Anaemia (MAHA)"
    elif pct("Spherocyte")  >  5: diagnosis = "Spherocytosis Pattern";            severity = "Moderate"; subtype = "Suspect Hereditary Spherocytosis / Haemolysis"
    elif pct("Microcytic")  > 20 and pct("Hypochromic") > 10: diagnosis = "Microcytic Hypochromic Anaemia"; severity = "Moderate"; subtype = "Suspect Iron Deficiency Anaemia"
    elif pct("Microcytic")  > 20: diagnosis = "Microcytic Anaemia";               severity = "Moderate"; subtype = "Suspect Iron Deficiency / Thalassaemia"
    elif pct("Macrocytic")  > 20: diagnosis = "Macrocytic Anaemia";               severity = "Moderate"; subtype = "Suspect Vitamin B12 / Folate Deficiency"
    elif pct("Hypochromic") > 20: diagnosis = "Hypochromic Anaemia";              severity = "Moderate"; subtype = "Suspect Iron Deficiency / Anaemia of Chronic Disease"
    elif pct("Target Cell") >  5: diagnosis = "Target Cell Morphology";           severity = "Mild";     subtype = "Suspect Thalassaemia / Liver Disease / HbC Disease"
    elif pct("Tear Drop")   >  5: diagnosis = "Teardrop Cell Pattern";            severity = "Moderate"; subtype = "Suspect Myelofibrosis / Extramedullary Haematopoiesis"
    elif pct("Elliptocyte") > 10: diagnosis = "Elliptocytosis Pattern";           severity = "Mild";     subtype = "Suspect Hereditary Elliptocytosis"

    return jsonify({
        "report_id":    f"RPT-{uuid.uuid4().hex[:8].upper()}",
        "image_id":     iid,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "patient":      patient,
        "specimen": {
            "type": "Peripheral Blood Smear", "stain": "Giemsa/Wright-Leishman",
            "total_rbc_counted": tot,
            "classifier": "MobileNetV3Large — Chula-RBC-12 (val acc 80.81%)"
        },
        "model_performance": {"mean_confidence_pct": mean_conf},
        "type_distribution":   td,
        "findings":            findings,
        "clinical_impression": diagnosis,
        "anaemia_subtype":     subtype,
        "severity":            severity,
        "recommendations": [
            "Correlate AI morphological findings with full CBC indices.",
            "Assess iron studies (Ferritin, TIBC) if microcytic/hypochromic pattern predominates.",
            "Assess Vitamin B12 and Folate levels if macrocytic pattern predominates.",
            "Manual review by haematologist advised for any severe pattern.",
            "Clinical review required if patient is symptomatic."
        ]
    })


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL — serve the built React app (frontend/dist) so ONE link does everything.
# Only active after `npm run build` inside /frontend. API routes above win first.
# ─────────────────────────────────────────────────────────────────────────────
from flask import send_from_directory
FRONTEND_DIST = _HERE.parent / 'frontend' / 'dist'

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if not (FRONTEND_DIST / 'index.html').exists():
        return ("Frontend not built. Run `npm run build` in /frontend, "
                "or use the dev server (npm run dev) at http://localhost:5173"), 404
    if path and (FRONTEND_DIST / path).is_file():
        return send_from_directory(FRONTEND_DIST, path)
    return send_from_directory(FRONTEND_DIST, 'index.html')


if __name__ == '__main__':
    app.run(port=5000, debug=True)