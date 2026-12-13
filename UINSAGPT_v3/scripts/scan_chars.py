"""Pindai seluruh berkas proyek untuk karakter asing dan kata tak.logis.

Karakter asing (CJK, Cyrillic, fullwidth) pernah muncul diam-diam di
komentar dan string karena kesalahan pengetikan. Skrip ini memindai berkas
teks (py, md, ipynb, txt, csv) dan mencetak lokasi yang perlu diperbaiki.
"""

import io
import pathlib
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

POLA = ['*.py', '*.md', '*.ipynb', '*.txt', '*.csv', '*.json']
SKIP = {'venv', '__pycache__', '.git', 'node_modules', 'outputs', 'models',
        'results', 'data'}

# Rentang karakter di luar ASCII yang tidak lazim dalam dokumen Indonesia.
ASING = [
    (0x2E80, 0x9FFF, 'CJK/Hanzi'),
    (0xAC00, 0xD7AF, 'Hangul'),
    (0x0400, 0x04FF, 'Cyrillic'),
    (0xFF01, 0xFF5E, 'fullwidth'),
    (0x3040, 0x30FF, 'Kana'),
    (0x1F300, 0x1FAFF, 'emoji blok'),
    (0x2190, 0x21FF, 'panah/ simbol'),
]


def pantau(path):
    try:
        teks = path.read_text(encoding='utf-8')
    except Exception:
        return []
    hasil = []
    for n, baris in enumerate(teks.split('\n'), 1):
        for i, ch in enumerate(baris):
            cp = ord(ch)
            for lo, hi, nama in ASING:
                if lo <= cp <= hi:
                    hasil.append((n, i, nama, ch, baris.strip()[:90]))
                    break
    return hasil


def main():
    root = pathlib.Path('.')
    total = 0
    for pola in POLA:
        for f in sorted(root.rglob(pola)):
            if any(bagian in SKIP for bagian in f.parts):
                continue
            for n, i, nama, ch, baris in pantau(f):
                total += 1
                print('%s:%d  [%s] U+%04X %r' % (f.as_posix(), n, nama, ord(ch), ch))
                print('    %s' % baris)
    print('\nTotal karakter asing: %d' % total)
    if total == 0:
        print('Bersih: tidak ada karakter asing di berkas yang dipindai.')


if __name__ == '__main__':
    main()
