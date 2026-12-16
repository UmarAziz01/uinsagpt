"""Demo fallback: jawaban yang akan diberikan untuk 5 soal yang tadinya gagal.

Menjalankan pipeline tanpa model (mode ekstraktif), jadi yang ditampilkan
adalah jalur yang diambil sistem: knowledge base atau RAG+fakta inti.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.fallback import FallbackEngine

GAGAL = [
    (2, 'Kapan UINSA didirikan'),
    (3, 'Siapa nama tokoh yang menjadi inspirasi nama UINSA'),
    (8, 'Siapa nama Rektor UINSA'),
    (9, 'Status akreditasi UINSA apa dan kapan status itu dicapai'),
    (10, 'Kelebihan UINSA dibanding universitas lain'),
]


def main():
    fb = FallbackEngine()
    print('=' * 78)
    print('LAPIS A - jawaban langsung dari knowledge base')
    print('=' * 78)
    for no, q in GAGAL:
        m = fb.best(q, min_score=C.KB_MATCH_STRONG)
        print('\n[%d] %s' % (no, q))
        if m is None:
            print('    -> TIDAK TERTANGKAP, lanjut ke jalur RAG')
            continue
        print('    entri : [%s] %s' % (m.entry['id'], m.entry['pertanyaan']))
        print('    skor  : %.2f (cakupan %.0f%%)' % (m.score, 100 * m.coverage))
        print('    sumber: %s' % m.source)
        print('    JAWABAN: %s' % ' '.join(m.answer.split()))

    print('\n' + '=' * 78)
    print('LAPIS B - fakta inti yang disisipkan ke setiap prompt')
    print('=' * 78)
    core = fb.core_chunk()
    print('  judul: %s | url: %s | panjang: %d karakter'
          % (core['title'], core['url'], len(core['text'])))
    print('  -> dipakai ketika retrieval tidak menemukan konteks yang tepat,')
    print('     sehingga model tetap punya jangkar fakta resmi UINSA.')


if __name__ == '__main__':
    main()
