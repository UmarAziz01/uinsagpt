"""Uji cepat: apakah retriever + generator sudah benar-benar jalan?

  python scripts/quick_test.py "Apa itu UINSA?"
  python scripts/quick_test.py --batch
  python scripts/quick_test.py --no-model          # hanya retriever, tanpa model

Dipakai juga sebagai pre-flight check sebelum ujian: kalau perintah ini gagal,
tidak ada gunanya menyalakan UI.
"""

import argparse
import io
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

# Konsol Windows memakai cp1252; teks jawaban model bisa memuat karakter
# di luar cp1252 dan membuat print gagal. Paksa UTF-8.
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


from src import config as C  # noqa: E402
from src.pipeline import UinsaGPT  # noqa: E402
from src.retriever import HybridRetriever, load_chunks  # noqa: E402

CONTOH = [
    'Apa itu UINSA?',
    'Bagaimana cara mendaftar menjadi mahasiswa baru?',
    'Berapa biaya uang kuliah?',
    'Di mana lokasi kampus UINSA?',
]


def main():
    ap = argparse.ArgumentParser(description='Uji cepat UINSAGPT v3')
    ap.add_argument('pertanyaan', nargs='*', default=CONTOH)
    ap.add_argument('--batch', action='store_true', help='jawab sekaligus (batch)')
    ap.add_argument('--no-model', action='store_true',
                    help='tanpa model: hanya retrieval + cuplikan konteks')
    ap.add_argument('--model', default=None, help='model dasar (default dari config)')
    ap.add_argument('--device', default=None, help='cuda atau cpu')
    ap.add_argument('--limit-chunks', type=int, default=0,
                    help='batasi jumlah chunk (untuk uji cepat)')
    ap.add_argument('--no-dense', action='store_true',
                    help='abaikan embedding dense (kalau indeks dense belum ada)')
    ap.add_argument('--build-dense', action='store_true',
                    help='hitung embedding dense bila belum ada (lama di CPU)')
    args = ap.parse_args()

    t0 = time.time()
    chunks = load_chunks()
    if args.limit_chunks:
        chunks = chunks[:args.limit_chunks]
    use_dense = not args.no_dense
    if use_dense and not args.build_dense and not C.DENSE_EMB.exists():
        print('[dense] embedding dense belum ada, pakai BM25 saja '
              '(jalankan scripts/build_index.py untuk menambahkannya)')
        use_dense = False
    retriever = HybridRetriever(chunks=chunks, device=args.device,
                                 persist=not args.limit_chunks,
                                 use_dense=use_dense, build_dense=args.build_dense)
    print('Model      :', C.BASE_MODEL)
    print('Adapter    :', C.LORA_DIR, '(ada)' if (C.LORA_DIR / 'adapter_config.json').exists() else '(belum dilatih)')
    print('Waktu muat : %.1f detik' % (time.time() - t0))
    print('-' * 70)

    generator = None
    if not args.no_model:
        from src.generator import Generator

        generator = Generator(base_model=args.model, device=args.device)

    bot = UinsaGPT(retriever=retriever, generator=generator)
    qs = args.pertanyaan or CONTOH

    t0 = time.time()
    if args.batch:
        out = bot.ask_batch(qs)
    else:
        out = [bot.ask(q) for q in qs]

    for q, r in zip(qs, out):
        print('\nQ:', q)
        print('A:', r['answer'][:600])
        for h in r['sources'][:2]:
            c = h['chunk']
            print('   - %s | RRF %.5f | BM25 %.2f | dense %.3f | %s'
                  % (c.get('category', '-'), h['score'], h['bm25_score'],
                     h['dense_score'], c.get('url', '-')[:70]))
    print('-' * 70)
    print('Total %.1f detik untuk %d pertanyaan' % (time.time() - t0, len(qs)))


if __name__ == '__main__':
    main()
