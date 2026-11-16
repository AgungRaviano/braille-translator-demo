"""Terjemahan awal Braille Indonesia tidak disingkat: sel Braille Unicode -> teks.

Aturan dari docs/label_mapping.md §4, tabel dari data/label_map.csv. Sel tanpa arti tetap ditampilkan
sebagai sel Braille, tidak ditebak. Tabel belum dicocokkan dengan pedoman resmi; belum mencakup Braille singkat.
Jalankan: python3 colab/terjemah_braille.py file_hasil.txt
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIGITS = dict(zip('abcdefghij', '1234567890'))
CAPITAL, NUMBER, DECIMAL = 32, 60, 40
PUNCT = {2: ',', 50: '.', 18: ':', 6: ';', 22: '!', 36: '-'}
CLOSE_QUOTE, QUESTION, PAREN = 52, 38, 54


def load_letters():
    with open(ROOT / 'data' / 'label_map.csv', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    return {int(r['label']): r['indonesia'] for r in rows if len(r['indonesia']) == 1}


def translate_word(word, letters):
    labels = [ord(c) - 0x2800 for c in word]
    out, number, caps, caps_word = [], False, False, False
    for i, lab in enumerate(labels):
        first, last = i == 0, i == len(labels) - 1
        if lab == NUMBER:
            number = True
        elif lab == CAPITAL:
            caps_word, caps = caps, True
        elif lab in letters:
            ch = letters[lab]
            if number and ch in DIGITS:
                out.append(DIGITS[ch])
            else:
                number = False
                out.append(ch.upper() if caps or caps_word else ch)
            caps = False
        elif number and lab == DECIMAL:
            out.append(',')
        elif number and lab == 2 and not last and letters.get(labels[i + 1]) in DIGITS:
            out.append('.')
        elif lab == QUESTION:
            number = False
            out.append('"' if first else '?')
        elif lab == CLOSE_QUOTE:
            number = False
            out.append('"')
        elif lab == PAREN:
            number = False
            out.append('(' if first else ')')
        elif lab in PUNCT:
            number = False
            out.append(PUNCT[lab])
        else:
            number = False
            out.append(chr(0x2800 + lab))  # tidak ditebak
    return ''.join(out)


def translate(text):
    letters = load_letters()
    return '\n'.join(' '.join(translate_word(w, letters) for w in line.split()) for line in text.splitlines())


if __name__ == '__main__':
    print(translate(Path(sys.argv[1]).read_text(encoding='utf-8')))
