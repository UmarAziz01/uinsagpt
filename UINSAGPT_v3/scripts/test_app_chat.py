"""Uji tab Chat tanpa model: jawaban harus datang dari knowledge base."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest

QUESTIONS = [
    'Apa kepanjangan dari UINSA',
    'Kapan UINSA didirikan',
    'Siapa nama tokoh yang menjadi inspirasi nama UINSA',
    'Siapa nama Rektor UINSA',
    'Status akreditasi UINSA apa dan kapan status itu dicapai',
    'Kelebihan UINSA dibanding universitas lain',
]


def main():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app' / 'app.py'),
                           default_timeout=120)
    at.run()
    print('app start, error:', [e.value for e in at.error])
    for q in QUESTIONS:
        at.chat_input[0].set_value(q).run()
        pesan = list(at.chat_message)
        if len(pesan) < 2:
            print('\n### %s\n   TIDAK ADA JAWABAN (error: %s)'
                  % (q, [e.value for e in at.error]))
            continue
        blok = pesan[-1]
        teks = '\n'.join(str(b.value) for b in blok.markdown)
        print('\n### %s' % q)
        print('   %s' % teks[:400].replace('\n', '\n   '))
    print('\nerror akhir:', [e.value for e in at.error])


if __name__ == '__main__':
    main()
