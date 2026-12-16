"""Tahap 1 v3: cleaning + chunking dokumen mentah menjadi korpus chunk.

Sumber data: data/raw/uinsa_scraped_raw.csv (hasil scraping UINSA, dipakai
ulang dari proyek sebelumnya - tidak ada crawling baru).

Output: data/processed/uinsa_chunks.jsonl
        {chunk_id, doc_id, title, url, text, category, scraped_at}
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.chunker import chunk_text, guess_category  # noqa: E402
from src.retriever import save_chunks  # noqa: E402
from src.text_cleaner import clean_text, extract_title  # noqa: E402

FALLBACK_CATEGORY = 'Kontak dan media resmi'


def _propagate_doc_category(chunks):
    """Isi chunk tanpa kategori ikut kategori dominan dokumennya.

    Chunk yang tidak memuat kata kunci kategori sering muncul di dokumen
    akademik (mis. abstracts repository). Kategori dokumen lebih informatif
    daripada kategori cadangan.
    """
    per_doc = defaultdict(list)
    for c in chunks:
        per_doc[c['doc_id']].append(c)
    for group in per_doc.values():
        counter = Counter(c['category'] for c in group if c['category'] != FALLBACK_CATEGORY)
        if not counter:
            continue
        doc_cat = counter.most_common(1)[0][0]
        for c in group:
            if c['category'] == FALLBACK_CATEGORY:
                c['category'] = doc_cat


def build_chunks(csv_path=None, out_path=None, min_chars=None, max_chars=None,
                 overlap=None, extra_csv=None) -> int:
    """Pecah semua dokumen menjadi chunk dan simpan sebagai JSONL.

    `csv_path` boleh berisi beberapa path dipisah koma. Knowledge base
    (`data/raw/kb_corpus.csv`) ditambahkan sebagai sumber korpus tersendiri
    sehingga dokumennya punya chunk dan bisa diambil retriever.
    """
    paths = []
    for p in str(csv_path or C.RAW_CSV).split(','):
        if p.strip():
            paths.append(Path(p.strip()))
    for p in str(extra_csv or '').split(','):
        p = p.strip()
        if p and Path(p).exists() and Path(p) not in paths:
            paths.append(Path(p))
    out_path = Path(out_path or C.CHUNKS_JSONL)
    for p in paths:
        if not p.exists():
            raise FileNotFoundError('data mentah belum ada: %s' % p)

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    chunks, n = [], 0
    for doc_no, row in enumerate(df.itertuples(index=False), start=1):
        raw = getattr(row, 'teks', '') or ''
        url = getattr(row, 'url', '') or ''
        tanggal = getattr(row, 'tanggal_scrape', '') or ''
        kategori = getattr(row, 'kategori', '') or ''
        if not str(raw).strip():
            continue

        title = extract_title(raw, url)
        text = clean_text(raw, url)
        if len(text) < 120:
            continue

        pieces = chunk_text(text, min_chars=min_chars, max_chars=max_chars,
                            overlap_chars=overlap)
        if not pieces:
            continue
        for i, piece in enumerate(pieces):
            chunks.append({
                'chunk_id': 'uinsa_%05d_%02d' % (doc_no, i),
                'doc_id': 'uinsa_%05d' % doc_no,
                'title': title,
                'url': url,
                'text': piece,
                'category': kategori or guess_category(piece, title, url),
                'scraped_at': str(tanggal),
            })
            n += 1

    _propagate_doc_category(chunks)
    save_chunks(chunks, out_path)
    print('[chunks] %d chunk dari %d dokumen (%s) -> %s'
          % (n, len(df), ', '.join(p.name for p in paths), out_path))
    return n


def main():
    ap = argparse.ArgumentParser(description='Bersihkan dan pecah dokumen UINSA jadi chunk')
    ap.add_argument('--csv', default=None,
                    help='file CSV mentah (boleh dipisah koma)')
    ap.add_argument('--extra-csv', default=None,
                    help='CSV tambahan, mis. data/raw/kb_corpus.csv')
    ap.add_argument('--out', default=None, help='file JSONL keluaran')
    ap.add_argument('--min-chars', type=int, default=None)
    ap.add_argument('--max-chars', type=int, default=None)
    ap.add_argument('--overlap', type=int, default=None)
    args = ap.parse_args()
    build_chunks(csv_path=args.csv, out_path=args.out,
                 min_chars=args.min_chars, max_chars=args.max_chars,
                 overlap=args.overlap, extra_csv=args.extra_csv)


if __name__ == '__main__':
    main()
