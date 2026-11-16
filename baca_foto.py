"""Demo lokal: foto Braille -> teks Indonesia, tanpa Colab dan tanpa Google Drive.

Alurnya sama dengan colab/05_tes_foto.ipynb: detektor dicoba di beberapa skala, skala dengan keyakinan rata-rata
tertinggi dipakai, sel dibaca CNN dan disusun jadi baris, lalu diterjemahkan dengan colab/terjemah_braille.py.
Model dibaca dari folder model/ (salinan dari MyDrive/braille_project/, lihat README.md).
Jalankan: python baca_foto.py [foto atau folder ...]   (tanpa argumen: semua foto di data/foto_uji/)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = None  # foto HP 200 MP melewati batas bawaan Pillow; file lokal milik sendiri
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'colab'))
from terjemah_braille import translate  # noqa: E402

MODEL_DIR = ROOT / 'model'
DET_CKPT = MODEL_DIR / 'braille_det_v2_skala_lebar_best.pth'
DET_CKPT_LAMA = MODEL_DIR / 'braille_det_v1_cn_s4_best.pth'  # dipakai kalau v2 belum ada
CNN_CKPT = MODEL_DIR / 'braille_cnn_v3_per_titik_32x32_none.pth'

INPUT_W = 864
STRIDE = 4
SCALES = (1.0, 0.85, 0.7, 0.55, 0.45, 0.35, 0.28, 0.22)  # lebar foto di dalam kanvas, sebagai pecahan INPUT_W
SCORE_THR = 0.3
NMS_FACTOR = 0.6
TOP_K = 1500
MIN_CELLS = 10
EXTS = ('.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp', '.webp', '.tif', '.tiff', '.gif')
ORIENTASI = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM, 5: Image.TRANSPOSE,
             6: Image.ROTATE_270, 7: Image.TRANSVERSE, 8: Image.ROTATE_90}  # tag EXIF Orientation, seperti ImageOps.exif_transpose
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class BrailleCNNv3(nn.Module):
    """CNN kecil: 3 blok konvolusi (16-32-64) + BatchNorm + 2 lapis fully connected."""

    def __init__(self, n_out=64, in_h=32, in_w=32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * (in_h // 8) * (in_w // 8), 128),
                                  nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):
        return self.head(self.features(x))


class DWSep(nn.Module):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cin, k, s, k // 2, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(),
                                 nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6())

    def forward(self, x):
        return self.net(x)


class IR(nn.Module):
    """Inverted residual, ekspansi 2."""

    def __init__(self, c, d=1):
        super().__init__()
        e = c * 2
        self.net = nn.Sequential(nn.Conv2d(c, e, 1, bias=False), nn.BatchNorm2d(e), nn.ReLU6(),
                                 nn.Conv2d(e, e, 3, padding=d, dilation=d, groups=e, bias=False), nn.BatchNorm2d(e), nn.ReLU6(),
                                 nn.Conv2d(e, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.net(x)


class CellDetector(nn.Module):
    """Input (B, 1, H, W) kelipatan 32. Output stride 4: heatmap (1), offset+log ukuran (4), 6 titik (6)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6())
        self.c4 = nn.Sequential(DWSep(16, 24, s=2), DWSep(24, 24, k=5))
        self.c8 = nn.Sequential(DWSep(24, 40, s=2), IR(40), IR(40))
        self.c16 = nn.Sequential(DWSep(40, 64, s=2), IR(64, 1), IR(64, 2), IR(64, 3))
        self.l16, self.l8 = nn.Conv2d(64, 48, 1), nn.Conv2d(40, 48, 1)
        self.f8 = DWSep(48, 48)
        self.p8, self.l4 = nn.Conv2d(48, 32, 1), nn.Conv2d(24, 32, 1)
        self.f4 = DWSep(32, 32)
        self.hm, self.reg = nn.Conv2d(32, 1, 1), nn.Conv2d(32, 4, 1)
        self.dots = nn.Sequential(DWSep(32, 32), nn.Conv2d(32, 6, 1))

    def forward(self, x):
        c4 = self.c4(self.stem(x))
        c8 = self.c8(c4)
        c16 = self.c16(c8)
        f8 = self.f8(F.interpolate(self.l16(c16), scale_factor=2, mode='nearest') + self.l8(c8))
        f4 = self.f4(F.interpolate(self.p8(f8), scale_factor=2, mode='nearest') + self.l4(c4))
        return self.hm(f4), self.reg(f4), self.dots(f4)


def load_models():
    det_path = DET_CKPT if DET_CKPT.exists() else DET_CKPT_LAMA
    missing = [p.name for p in (det_path, CNN_CKPT) if not p.exists()]
    if missing:
        sys.exit(f'File model belum ada di {MODEL_DIR}: {", ".join(missing)}\n'
                 'Minta file itu ke pengirim project lalu taruh di folder itu, lihat README.md.')
    print('Detektor:', det_path.name, '| CNN:', CNN_CKPT.name, '| device', DEVICE)
    det, cnn = CellDetector(), BrailleCNNv3(6, 32, 32)
    for model, path, weights_only in ((det, det_path, False), (cnn, CNN_CKPT, True)):  # detektor v1 berisi angka numpy
        try:
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=weights_only)['model_state_dict'])
        except Exception as e:  # unduhan terpotong, halaman HTML, atau file lain dengan nama yang sama
            sys.exit(f'File model {path} rusak atau bukan file yang benar ({type(e).__name__}).\n'
                     'Minta ulang file itu ke pengirim project, lihat README.md.')
    return det.to(DEVICE).eval(), cnn.to(DEVICE).eval()


@torch.no_grad()
def detect(det, pil, scale):
    """Foto diperkecil ke kanvas lebar INPUT_W; hasil berupa kotak relatif terhadap foto, dan skor."""
    W, H = pil.size
    w = max(int(round(INPUT_W * scale)), 32)
    h = max(int(round(w * H / W)), 32)
    arr = np.asarray(pil.resize((w, h), Image.BILINEAR), dtype=np.float32)
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)
    cw = INPUT_W if w <= INPUT_W else w + (32 - w % 32) % 32
    ch = h + (32 - h % 32) % 32
    canvas = np.pad(arr, ((0, ch - h), (0, cw - w)), mode='edge')  # sama dengan notebook 04
    cw32 = cw + (32 - cw % 32) % 32
    if cw32 != cw:
        canvas = np.pad(canvas, ((0, 0), (0, cw32 - cw)))
    hm_o, reg_o, _ = det(torch.from_numpy(canvas)[None, None].to(DEVICE))
    s = torch.sigmoid(hm_o)
    peak = (F.max_pool2d(s, 3, 1, 1) == s) & (s >= SCORE_THR)
    ys, xs = torch.nonzero(peak[0, 0], as_tuple=True)
    scores = s[0, 0, ys, xs]
    order = scores.argsort(descending=True)[:TOP_K]
    ys, xs, scores = ys[order], xs[order], scores[order].cpu().numpy()
    reg = reg_o[0][:, ys, xs]
    cx, cy = ((xs + reg[0]) * STRIDE).cpu().numpy(), ((ys + reg[1]) * STRIDE).cpu().numpy()
    bw, bh = reg[2].exp().cpu().numpy(), reg[3].exp().cpu().numpy()
    alive = np.ones(len(cx), bool)
    for i in range(len(cx)):
        if alive[i]:
            near = (np.abs(cx - cx[i]) < NMS_FACTOR * bw[i]) & (np.abs(cy - cy[i]) < NMS_FACTOR * bh[i])
            near[:i + 1] = False
            alive[near] = False
    inside = alive & (cx < w) & (cy < h)  # puncak di area padding bukan sel
    cx, cy, bw, bh, scores = cx[inside], cy[inside], bw[inside], bh[inside], scores[inside]
    return np.stack([(cx - bw / 2) / w, (cy - bh / 2) / h, (cx + bw / 2) / w, (cy + bh / 2) / h], axis=1), scores


@torch.no_grad()
def read_cells(cnn, pil, boxes):
    W, H = pil.size
    crops = np.zeros((len(boxes), 32, 32), dtype=np.uint8)
    for i, (l, t, r, b) in enumerate(boxes):
        x0, y0 = max(int(round(l * W)), 0), max(int(round(t * H)), 0)
        x1, y1 = min(int(round(r * W)), W), min(int(round(b * H)), H)
        if x1 > x0 and y1 > y0:
            crops[i] = np.asarray(pil.crop((x0, y0, x1, y1)).resize((32, 32), Image.BILINEAR), dtype=np.uint8)
    if not len(crops):
        return np.zeros(0, dtype=int), np.zeros(0)
    x = torch.from_numpy(crops.astype(np.float32) / 255.0)[:, None].to(DEVICE)
    p = torch.sigmoid(cnn(x))
    bits = (p >= 0.5).long()
    labels = (bits << torch.arange(6, device=DEVICE)).sum(1).cpu().numpy()
    conf = torch.where(bits == 1, p, 1 - p).prod(1).cpu().numpy()
    conf[(boxes[:, 0] < 0) | (boxes[:, 1] < 0) | (boxes[:, 2] > 1) | (boxes[:, 3] > 1)] = 0.0  # sel terpotong tepi foto
    return labels, conf


def to_lines(boxes, labels, W, H):
    """Susun sel jadi baris teks sel Braille Unicode. Aturan AngelinaReader: 0,6 × tinggi baris, celah kata 1,25 × jarak sel."""
    if not len(boxes):
        return []
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    h, w = np.median(boxes[:, 3] - boxes[:, 1]), np.median(boxes[:, 2] - boxes[:, 0])
    xp, yp, hp = cx * W, cy * H, h * H
    spread = lambda t: np.bincount(((yp - xp * t - (yp - xp * t).min()) / (0.5 * hp)).astype(int)).astype(float).var()
    slope = max(np.tan(np.radians(np.arange(-8, 8.01, 0.25))), key=spread)  # kemiringan baris di foto
    cy = (yp - xp * slope) / H
    print(f'Kemiringan baris: {np.degrees(np.arctan(slope)):.2f} derajat')
    order = np.argsort(cy)
    lines, cur = [], [order[0]]
    for i in order[1:]:
        if cy[i] - np.mean(cy[cur]) < 0.6 * h:
            cur.append(i)
        else:
            lines.append(cur)
            cur = [i]
    lines.append(cur)
    out = []
    for ln in lines:
        ln = sorted(ln, key=lambda i: cx[i])
        text = chr(0x2800 + int(labels[ln[0]]))
        for a, b in zip(ln, ln[1:]):
            text += (' ' if cx[b] - cx[a] > 1.25 * 1.15 * w else '') + chr(0x2800 + int(labels[b]))
        out.append(text)
    return out


def pitch_ratio(b):
    """Jarak pusat sel ke tetangga kanan/kiri dibagi lebar kotak: tidak bergantung pada skala hasil regresi."""
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    dx, dy = np.abs(cx[:, None] - cx), np.abs(cy[:, None] - cy)
    dx[(dy > 0.3 * np.median(b[:, 3] - b[:, 1])) | (dx == 0)] = np.inf
    m = dx.min(1)
    return float(np.median(m[np.isfinite(m)]) / np.median(b[:, 2] - b[:, 0])) if np.isfinite(m).any() else 0.0


def find_photos(args, out_dir):
    paths = []
    for a in args or [ROOT / 'data' / 'foto_uji']:
        p = Path(a)
        if p.is_dir():
            try:
                files = sorted(q for q in p.iterdir() if q.is_file() and not q.name.startswith('.'))
            except OSError as e:
                print(f'Lewati folder {a}: tidak bisa dibaca ({e}).')
                continue
            if p.resolve() == out_dir.resolve():  # file hasil dari run sebelumnya bukan foto
                files = [q for q in files if not q.name.startswith('hasil_') and q.name != 'ringkasan.csv']
            other = [q.name for q in files if q.suffix.lower() not in EXTS]
            if other:
                print(f'Di {a} dilewati (bukan JPG/PNG/BMP/WEBP/TIFF/GIF; HEIC ubah dulu ke JPG): '
                      + ', '.join(other[:10]) + (' ...' if len(other) > 10 else ''))
            paths += [q for q in files if q.suffix.lower() in EXTS]
        elif p.is_file():
            paths.append(p)
        else:
            print(f'Lewati {a}: file atau folder tidak ditemukan.')
    return paths


def open_photo(path):
    """Grayscale 8-bit, diputar sesuai tag EXIF supaya sama dengan yang terlihat di layar (foto HP)."""
    with Image.open(path) as im:
        try:
            turn = ORIENTASI.get(im.getexif().get(0x0112))
        except Exception:  # EXIF rusak: anggap tidak diputar
            turn = None
        if im.mode in ('I;16', 'I;16L', 'I;16B', 'I'):  # scan 16-bit: skala ke 8-bit, jangan dipotong jadi putih
            a = np.asarray(im, dtype=np.float32)
            im = Image.fromarray((a / 257 if a.max() > 255 else a).clip(0, 255).astype(np.uint8))
        elif im.mode in ('RGBA', 'LA', 'PA') or 'transparency' in im.info:  # latar transparan jadi putih, seperti di layar
            bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
            bg.alpha_composite(im.convert('RGBA'))
            im = bg
        gray = im.convert('L')
    return gray.transpose(turn) if turn else gray


def read_photo(det, cnn, name, pil, out_dir):
    """Sama dengan loop utama notebook 05. Hasil None kalau tidak ada skala dengan sel yang cukup."""
    rows = []
    for s in SCALES:
        boxes, scores = detect(det, pil, s)
        cnn_conf = float(np.median(read_cells(cnn, pil, boxes)[1])) if len(boxes) else 0.0
        rows.append({'skala': s, 'n_sel': len(boxes), 'skor_rata2': float(scores.mean()) * cnn_conf if len(scores) else 0.0,
                     'lebar_sel_px': float(np.median(boxes[:, 2] - boxes[:, 0]) * INPUT_W * s) if len(boxes) else 0.0,
                     'jarak_per_lebar': pitch_ratio(boxes) if len(boxes) > 1 else 0.0})
    rows = [{k: float(np.round(v, 3)) if isinstance(v, float) else v for k, v in r.items()} for r in rows]  # = .round(3)
    print(f'\n=== {name} {pil.size} ===')
    print(f"{'skala':>6} {'n_sel':>6} {'skor_rata2':>11} {'lebar_sel_px':>13} {'jarak_per_lebar':>16}")
    for r in rows:
        print(f"{r['skala']:>6} {r['n_sel']:>6} {r['skor_rata2']:>11} {r['lebar_sel_px']:>13} {r['jarak_per_lebar']:>16}")
    usable = [r for r in rows if r['n_sel'] >= max(MIN_CELLS, 0.25 * max(r['n_sel'] for r in rows))]
    if not usable:
        print('Tidak ada skala dengan sel yang cukup.')
        return None, {'foto': name, 'skala': None, 'n_sel': 0, 'keyakinan_cnn': 0.0}
    best = max(usable, key=lambda r: r['skor_rata2'])['skala']  # yang pertama kalau seri, seperti idxmax
    boxes, scores = detect(det, pil, best)
    labels, conf = read_cells(cnn, pil, boxes)
    print(f'Skala terpilih {best} | {len(boxes)} sel | keyakinan CNN median {np.median(conf):.3f} | '
          f'sel ragu (< 0,9): {(conf < 0.9).mean():.0%} | pola kosong: {(labels == 0).sum()}')
    lines = to_lines(boxes, labels, *pil.size)
    result = {'skala': best, 'n_sel': len(boxes), 'ragu': float((conf < 0.9).mean()), 'braille': lines,
              'teks': translate('\n'.join(lines))}
    W, H = pil.size
    k = max(1, 1000 // max(W, H))
    im = pil.convert('RGB').resize((W * k, H * k))
    dr = ImageDraw.Draw(im)
    for b, c in zip(boxes, conf):
        dr.rectangle([b[0] * W * k, b[1] * H * k, b[2] * W * k, b[3] * H * k], outline=(0, 200, 0) if c >= 0.9 else (255, 0, 0))
    out = out_dir / f'hasil_{name}'
    if out.suffix.lower() not in ('.jpg', '.jpeg', '.png'):  # TIFF terkompresi, tanpa ekstensi, dll. tidak bisa disimpan apa adanya
        out = out.with_name(out.name + '.jpg')
    im.save(out, quality=88)
    return result, {'foto': name, 'skala': best, 'n_sel': len(boxes), 'keyakinan_cnn': float(np.median(conf))}


def main():
    ap = argparse.ArgumentParser(description='Baca foto Braille jadi teks Indonesia (demo lokal).')
    ap.add_argument('foto', nargs='*', help='file foto atau folder berisi foto (bawaan: data/foto_uji/)')
    ap.add_argument('--keluar', default=str(ROOT / 'hasil'), help='folder hasil (bawaan: hasil/)')
    args = ap.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # sel Braille tidak bikin crash di konsol Windows
    det, cnn = load_models()
    out_dir = Path(args.keluar)
    paths = find_photos(args.foto, out_dir)
    if not paths:
        sys.exit('Tidak ada foto untuk dibaca (format: ' + ', '.join(EXTS) + ').')
    out_dir.mkdir(parents=True, exist_ok=True)

    results, summary, used = {}, [], set()
    for path in paths:
        name, i = path.name, 2
        while name.lower() in used:  # nama sama dari folder berbeda (Windows/macOS tidak membedakan huruf besar)
            name, i = f'{path.stem}_{i}{path.suffix}', i + 1
        used.add(name.lower())
        try:
            pil = open_photo(path)
        except Exception as e:  # mis. HEIC, file terpotong, EXIF aneh
            hint = ' Ubah dulu ke JPG atau PNG.' if isinstance(e, UnidentifiedImageError) else ''
            print(f'\nLewati {path}: tidak bisa dibuka ({type(e).__name__}: {e}).{hint}')
            continue
        results[name], row = read_photo(det, cnn, name, pil, out_dir)
        summary.append(row)
    if not summary:
        sys.exit(f'Tidak ada foto yang bisa dibuka. Hasil lama di {out_dir} tidak diubah.')

    output = []
    for name, r in results.items():
        if r is None:
            output.append(f'=== {name} | tidak ada sel Braille yang terbaca\n')
            continue
        warn = '  [HASIL TIDAK BISA DIPERCAYA: banyak sel ragu]' if r['ragu'] > 0.3 else ''
        output.append(f"=== {name} | {r['n_sel']} sel | ragu {r['ragu']:.0%}{warn}\n{r['teks']}\n")
    output = '\n'.join(output)
    print('\n' + output)
    try:  # di Windows file yang masih dibuka di Excel/Notepad terkunci; teks sudah tercetak di atas
        (out_dir / 'hasil_teks.txt').write_text(output, encoding='utf-8')
        with open(out_dir / 'ringkasan.csv', 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=['foto', 'skala', 'n_sel', 'keyakinan_cnn'])
            writer.writeheader()
            writer.writerows(summary)
    except PermissionError as e:
        sys.exit(f'{e.filename} tidak bisa ditulis (masih dibuka di program lain?). Tutup file itu lalu jalankan lagi.')
    print(f'Hasil disimpan di {out_dir} (hasil_teks.txt, ringkasan.csv, gambar hasil_*: kotak hijau = CNN yakin, merah = ragu)')


if __name__ == '__main__':
    main()
