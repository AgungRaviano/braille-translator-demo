
import io
import sys
import time
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

# =========================================================
# 1. LOKASI PROJECT DAN IMPORT AI RAVIANO
# =========================================================

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

# Supaya Python bisa menemukan baca_foto.py
sys.path.insert(0, str(ROOT))

import baca_foto as bf

MAX_BYTES = 8 * 1024 * 1024

app = FastAPI(
    title="Raviano - AI Braille Translator",
    description="API penerjemah Braille menggunakan Cell Detector dan CNN Raviano"
)

# Model disimpan di memory agar tidak dimuat berulang kali
detector = None
cnn = None


# =========================================================
# 2. LOAD MODEL
# =========================================================

def get_models():
    global detector, cnn

    if detector is None or cnn is None:
        detector, cnn = bf.load_models()

    return detector, cnn


# =========================================================
# 3. MENGUBAH DETEKSI MENJADI DATA FRONTEND
# =========================================================

def build_frontend_data(pil, boxes, labels, confidences):

    W, H = pil.size

    if len(boxes) == 0:
        return [], []

    # Posisi tengah setiap sel
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2

    h = np.median(boxes[:, 3] - boxes[:, 1])
    w = np.median(boxes[:, 2] - boxes[:, 0])

    xp = cx * W
    yp = cy * H

    hp = h * H

    # Menghitung kemiringan baris seperti pipeline Raviano
    spread = lambda t: np.bincount(
        ((yp - xp * t - (yp - xp * t).min()) / (0.5 * hp)).astype(int)
    ).astype(float).var()

    slope = max(
        np.tan(np.radians(np.arange(-8, 8.01, 0.25))),
        key=spread
    )

    corrected_y = (yp - xp * slope) / H

    order = np.argsort(corrected_y)

    # Mengelompokkan sel menjadi baris
    rows = []
    current = [order[0]]

    for i in order[1:]:

        if corrected_y[i] - np.mean(corrected_y[current]) < 0.6 * h:
            current.append(i)
        else:
            rows.append(current)
            current = [i]

    rows.append(current)

    words = []
    chars = [""] * len(boxes)

    # Tanda kapital dan angka dari translator Raviano
    CONTROL_LABELS = {32, 60}

    for row in rows:

        row = sorted(row, key=lambda i: cx[i])

        gaps = [
            cx[b] - cx[a]
            for a, b in zip(row, row[1:])
        ]

        base_gap = (
            median(sorted(gaps)[:max(1, len(gaps) * 2 // 3)])
            if gaps else 0
        )

        groups = [[row[0]]]

        # Memisahkan sel berdasarkan jarak antarkata
        for k, gap in enumerate(gaps):

            if base_gap and gap > 1.25 * 1.15 * w:
                groups.append([])

            groups[-1].append(row[k + 1])

        for group in groups:

            # Mengubah label CNN menjadi karakter Braille Unicode
            braille_word = "".join(
                chr(0x2800 + int(labels[i]))
                for i in group
            )

            # Menggunakan translator asli Raviano
            translated = bf.translate(braille_word)

            if not translated:
                continue

            word_conf = float(
                min(confidences[i] for i in group)
            )

            # Indeks sel yang bukan tanda kapital/angka
            char_indices = [
                i for i in group
                if int(labels[i]) not in CONTROL_LABELS
            ]

            # Memetakan karakter hasil terjemahan ke kotak
            output_chars = list(translated)

            for j, idx in enumerate(char_indices):

                if j < len(output_chars):
                    chars[idx] = output_chars[j]

            words.append({
                "text": translated,
                "box_ids": [int(i) for i in group],
                "conf": round(word_conf, 6)
            })

    # Mengubah koordinat relatif menjadi koordinat gambar asli
    frontend_boxes = []

    for i, (box, label, confidence) in enumerate(
        zip(boxes, labels, confidences)
    ):

        x1, y1, x2, y2 = box

        frontend_boxes.append({
            "x1": float(x1 * W),
            "y1": float(y1 * H),
            "x2": float(x2 * W),
            "y2": float(y2 * H),
            "label": int(label),
            "char": chars[i],
            "conf": float(confidence)
        })

    return frontend_boxes, words


# =========================================================
# 4. API HEALTH CHECK
# =========================================================

@app.get("/health")
def health():

    det_path = (
        bf.DET_CKPT
        if bf.DET_CKPT.exists()
        else bf.DET_CKPT_LAMA
    )

    return {
        "status": "ok",
        "model_found": (
            det_path.exists()
            and bf.CNN_CKPT.exists()
        ),
        "detector": det_path.name,
        "cnn": bf.CNN_CKPT.name,
        "device": bf.DEVICE
    }


# =========================================================
# 5. API TRANSLATE
# =========================================================

@app.post("/api/translate")
def translate(
    image: UploadFile = File(...),
    conf: float = Form(0.4),
    koreksi: bool = Form(False)
):

    start_time = time.perf_counter()

    # Membaca foto
    data = image.file.read(MAX_BYTES + 1)

    if len(data) > MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar maksimal 8 MB."
        )

    # Membaca gambar menggunakan fungsi Raviano
    suffix = Path(image.filename or "upload.jpg").suffix.lower()

    if suffix not in bf.EXTS:
        suffix = ".jpg"

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:

            temp.write(data)
            temp_path = Path(temp.name)

        pil = bf.open_photo(temp_path)

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak valid. Gunakan JPG, PNG, atau WEBP."
        )

    finally:

        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    # Memastikan model tersedia
    try:
        det, model_cnn = get_models()

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model AI gagal dimuat: {str(e)}"
        )

    # =====================================================
    # 6. MEMILIH SKALA TERBAIK
    # Mengikuti algoritma read_photo() Raviano
    # =====================================================

    scale_results = []

    for scale in bf.SCALES:

        detected_boxes, scores = bf.detect(
            det,
            pil,
            scale
        )

        if len(detected_boxes):

            _, cell_conf = bf.read_cells(
                model_cnn,
                pil,
                detected_boxes
            )

            cnn_conf = float(np.median(cell_conf))

        else:
            cnn_conf = 0.0

        scale_results.append({
            "skala": scale,
            "n_sel": len(detected_boxes),
            "skor_rata2": (
                float(scores.mean()) * cnn_conf
                if len(scores) else 0.0
            )
        })

    usable = [
        r for r in scale_results
        if r["n_sel"] >= max(
            bf.MIN_CELLS,
            0.25 * max(x["n_sel"] for x in scale_results)
        )
    ]

    if not usable:

        return {
            "text": "",
            "text_corrected": None,
            "words": [],
            "n_chars": 0,
            "boxes": [],
            "width": pil.width,
            "height": pil.height,
            "timing_ms": {
                "total": round(
                    (time.perf_counter() - start_time) * 1000
                )
            }
        }

    best_scale = max(
        usable,
        key=lambda r: r["skor_rata2"]
    )["skala"]

    # =====================================================
    # 7. DETEKSI DAN KLASIFIKASI FINAL
    # =====================================================

    detected_boxes, detector_scores = bf.detect(
        det,
        pil,
        best_scale
    )

    labels, confidences = bf.read_cells(
        model_cnn,
        pil,
        detected_boxes
    )

    # Menyusun pola Braille menjadi baris
    braille_lines = bf.to_lines(
        detected_boxes,
        labels,
        *pil.size
    )

    # Menerjemahkan menggunakan translator Raviano
    translated_text = bf.translate(
        "\n".join(braille_lines)
    )

    # Membuat kotak deteksi dan data kata
    frontend_boxes, words = build_frontend_data(
        pil,
        detected_boxes,
        labels,
        confidences
    )

    total_time = round(
        (time.perf_counter() - start_time) * 1000
    )

    # =====================================================
    # 8. RESPONSE JSON UNTUK FRONTEND
    # =====================================================

    return {
        "text": translated_text,
        "text_corrected": None,
        "words": words,
        "n_chars": len(detected_boxes),
        "boxes": frontend_boxes,
        "width": pil.width,
        "height": pil.height,
        "timing_ms": {
            "total": total_time
        },
        "model_info": {
            "detector": "CellDetector",
            "classifier": "BrailleCNNv3",
            "scale": best_scale,
            "confidence_median": (
                float(np.median(confidences))
                if len(confidences) else 0.0
            )
        }
    }


# =========================================================
# 9. MENAMPILKAN FRONTEND
# =========================================================

app.mount(
    "/",
    StaticFiles(
        directory=BASE / "static",
        html=True
    ),
    name="static"
)
