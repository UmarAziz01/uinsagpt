"""Cek cepat: apakah 10 pertanyaan fallback tertangkap?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.fallback import FallbackEngine

QUESTIONS = [
    'Apa kepanjangan dari UINSA',
    'Kapan UINSA didirikan',
    'Siapa nama tokoh yang menjadi inspirasi nama UINSA',
    'Apa saja fakultas yang ada di UINSA',
    'Dimana lokasi kampus UINSA',
    'Konsep Integrated Twin Towers adalah',
    'Apa saja program studi yang tersedia di Fakultas Sains dan Teknologi UINSA',
    'Siapa nama Rektor UINSA',
    'Status akreditasi UINSA apa dan kapan status itu dicapai',
    'Kelebihan UINSA dibanding universitas lain',
]


def main():
    fb = FallbackEngine()
    print('entri KB terbaca: %d' % len(fb.entries))
    print('ambang: strong=%.2f min=%.2f\n' % (C.KB_MATCH_STRONG, C.KB_MATCH_MIN))
    for q in QUESTIONS:
        hits = fb.match(q, topn=3)
        print('### %s' % q)
        if not hits:
            print('   TIDAK ADA MATCH -> jalur RAG\n')
            continue
        best = hits[0]
        if best.score >= C.KB_MATCH_STRONG:
            tag = 'KB-LANGKAH'
        elif best.score >= C.KB_MATCH_MIN:
            tag = 'kb-lembut (hanya kalau model menolak)'
        else:
            tag = 'RAG + fakta inti'
        for m in hits:
            print('   %.3f (cov %.2f prec %.2f) [%s] %s'
                  % (m.score, m.coverage, m.precision, m.entry['id'],
                     m.question[:60]))
        print('   -> %s\n' % tag)


if __name__ == '__main__':
    main()
