# """Ubah kotak deteksi YOLO (label = jumlah 2^(titik-1)) menjadi teks, baris, dan kata."""
from statistics import median

D = {'a':'1','b':'12','c':'14','d':'145','e':'15','f':'124','g':'1245','h':'125','i':'24','j':'245',
     'k':'13','l':'123','m':'134','n':'1345','o':'135','p':'1234','q':'12345','r':'1235','s':'234',
     't':'2345','u':'136','v':'1236','w':'2456','x':'1346','y':'13456','z':'1356'}
P = {',':'2', ';':'23', ':':'25', '.':'256', '!':'235', '-':'36'}


def _mask(dots):
    return sum(1 << (int(d) - 1) for d in dots)


LETTER = {_mask(v): k for k, v in D.items()}
PUNCT = {_mask(v): k for k, v in P.items()}
CAPS, NUM = 32, 60                      # titik 6 = kapital, titik 3456 = tanda angka
DIGIT = dict(zip('abcdefghij', '1234567890'))
ROW_K, SPACE_K = 0.6, 1.6               # ambang baris (x tinggi median) dan spasi (x jarak antar sel)


def _cy(b): return (b['y1'] + b['y2']) / 2
def _cx(b): return (b['x1'] + b['x2']) / 2


def _rows(boxes):
    mh = median(b['y2'] - b['y1'] for b in boxes)
    rows, cur = [], []
    for i in sorted(range(len(boxes)), key=lambda i: _cy(boxes[i])):
        if cur and abs(_cy(boxes[i]) - sum(_cy(boxes[j]) for j in cur) / len(cur)) > ROW_K * mh:
            rows.append(cur)
            cur = []
        cur.append(i)
    if cur:
        rows.append(cur)
    return rows


def decode(boxes):
    """boxes: list dict {x1,y1,x2,y2,label,conf}. Mengembalikan teks, kata, dan karakter tiap kotak."""
    chars, words, lines = [''] * len(boxes), [], []
    if not boxes:
        return {'text': '', 'words': [], 'chars': chars}
    for row in _rows(boxes):
        row.sort(key=lambda i: _cx(boxes[i]))
        gaps = [_cx(boxes[b]) - _cx(boxes[a]) for a, b in zip(row, row[1:])]
        base = median(sorted(gaps)[:max(1, len(gaps) * 2 // 3)]) if gaps else 0
        groups = [[row[0]]]
        for k, g in enumerate(gaps):
            if base and g > SPACE_K * base:
                groups.append([])
            groups[-1].append(row[k + 1])
        line = []
        for grp in groups:
            caps = num = False
            w = ''
            for i in grp:
                lab = boxes[i]['label']
                if lab == CAPS:
                    caps = True
                    continue
                if lab == NUM:
                    num = True
                    continue
                ch = LETTER.get(lab) or PUNCT.get(lab) or '?'
                if num and ch in DIGIT:
                    ch = DIGIT[ch]
                elif caps and ch.isalpha():
                    ch = ch.upper()
                caps = False
                chars[i] = ch
                w += ch
            if w:
                words.append({'text': w, 'box_ids': grp, 'conf': round(min(boxes[i]['conf'] for i in grp), 3)})
                line.append(w)
        lines.append(' '.join(line))
    return {'text': '\n'.join(lines), 'words': words, 'chars': chars}
