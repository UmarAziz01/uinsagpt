"""Jalankan 60 soal simulasi UAS pada sistem RAG UINSAGPT v3.

Menghitung key-fact accuracy (seberapa banyak kunci fakta soal yang muncul
di jawaban) dan tingkat penolakan, lalu menyimpan hasil ke CSV.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

# Konsol Windows memakai cp1252; teks jawaban model bisa memuat karakter
# di luar cp1252 dan membuat print gagal. Paksa UTF-8.
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


from src import config as C  # noqa: E402
from src.metrics import key_fact_accuracy as _key_fact_accuracy  # noqa: E402
from src.metrics import quality_score  # noqa: E402
from src.prompt_template import is_refusal  # noqa: E402
from src.retriever import HybridRetriever, load_chunks  # noqa: E402


def load_uas(path=None):
    path = Path(path or C.UAS_SIM_CSV)
    with io.open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def run_uas(generator=None, retriever=None, csv_path=None, out_path=None,
            top_k=None, use_dense=True, device=None, build_dense=False):
    """Jawab semua soal UAS dan simpan hasil beserta skornya."""
    top_k = C.TOP_K_CONTEXT if top_k is None else top_k
    rows = load_uas(csv_path)
    if retriever is None:
        retriever = HybridRetriever(chunks=load_chunks(), use_dense=use_dense,
                                    device=device, build_dense=build_dense)

    from src.generator import format_answer

    hasil, kf_all, refusals = [], [], 0
    for row in rows:
        q = row['pertanyaan']
        hits = retriever.search(q, k=max(top_k, C.TOP_K_RETRIEVE))
        ctx = [h['chunk'] for h in hits[:top_k]]
        if generator is not None:
            answer = format_answer(generator.generate(q, ctx), ctx)
        else:
            answer = ' '.join(c['text'] for c in ctx)[:600]
        kf = _key_fact_accuracy(row.get('kunci_fakta'), answer)
        refused = is_refusal(answer)
        refusals += 1 if refused else 0
        if kf is not None:
            kf_all.append(kf)
        hasil.append({
            'pertanyaan': q,
            'kunci_fakta': row.get('kunci_fakta'),
            'kategori': row.get('kategori'),
            'jawaban': answer,
            'key_fact_accuracy': '' if kf is None else round(kf, 3),
            'refusal': refused,
            'sumber': ' | '.join(sorted({c.get('url', '') for c in ctx}))[:300],
            'top_skor': round(hits[0]['score'], 5) if hits else 0.0,
        })

    out_path = Path(out_path or (C.RESULTS / 'uas_simulasi_hasil.csv'))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(out_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hasil[0].keys()))
        w.writeheader()
        w.writerows(hasil)

    ringkasan = {
        'n_soal': len(rows),
        'key_fact_accuracy': round(sum(kf_all) / len(kf_all), 4) if kf_all else 0.0,
        'refusal_rate': round(refusals / len(rows), 4),
        'benar_sempurna': sum(1 for h in hasil if h['key_fact_accuracy'] == 1.0),
    }
    # Simulasi UAS tidak menyimpan jawaban acuan, jadi ROUGE-L tidak dihitung;
    # skor kualitas di sini hanya berbasis kunci fakta dan guardrail.
    ringkasan['quality_score'] = quality_score({
        'key_fact_accuracy': ringkasan['key_fact_accuracy'],
        'refusal_recall': ringkasan['refusal_rate'],
    })
    (C.RESULTS / 'uas_simulasi_ringkasan.json').write_text(
        json.dumps(ringkasan, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(ringkasan, ensure_ascii=False, indent=2))
    print('hasil -> %s' % out_path)
    return hasil, ringkasan


def main():
    ap = argparse.ArgumentParser(description='Jalankan simulasi UAS UINSAGPT v3')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--no-dense', action='store_true')
    ap.add_argument('--no-model', action='store_true',
                    help='tanpa model: pakai cuplikan konteks sebagai jawaban')
    ap.add_argument('--build-dense', action='store_true',
                    help='hitung embedding dense bila indeksnya belum ada')
    ap.add_argument('--4bit', dest='load_4bit', action='store_true',
                    help='muat model dasar terkuantisasi 4-bit (hemat VRAM)')
    args = ap.parse_args()

    generator = None
    if not args.no_model:
        from src.generator import Generator

        generator = Generator(device=args.device, load_4bit=args.load_4bit)
    run_uas(generator=generator, csv_path=args.csv, out_path=args.out,
            use_dense=not args.no_dense, device=args.device,
            build_dense=args.build_dense)


if __name__ == '__main__':
    main()
