"""Tahap 2 v3: bangun indeks leksikal BM25 dan indeks dense (E5).

Output:
  data/processed/bm25_index.pkl      indeks BM25 (scipy sparse)
  data/vectordb/dense_embeddings.npy matriks embedding chunk (float32)
  data/vectordb/dense_meta.json      metadata model + jumlah chunk

Jalankan di Colab (GPU) untuk korpus penuh, atau di lokal (CPU) untuk data
kecil. Indeks yang sudah ada dilewati kecuali dipaksa dibangun ulang.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.retriever import BM25Index, DenseEncoder, doc_tokens, load_chunks  # noqa: E402


def build_bm25(chunks, force=False):
    if C.BM25_INDEX.exists() and not force:
        try:
            index = BM25Index.load()
        except ValueError:
            index = None
        if index is not None and index.n_docs == len(chunks):
            print('[bm25] sudah ada: %s' % C.BM25_INDEX)
            return index
        print('[bm25] indeks lama tidak cocok, dibangun ulang')
    t0 = time.time()
    index = BM25Index().fit([doc_tokens(c) for c in chunks])
    index.save()
    print('[bm25] %d chunk, %d term, %.1f dtk' % (index.n_docs, len(index.vocab),
                                                   time.time() - t0))
    return index


def build_dense(chunks, force=False, device=None, batch_size=64):
    if C.DENSE_EMB.exists() and C.DENSE_META.exists() and not force:
        meta = json.loads(C.DENSE_META.read_text(encoding='utf-8'))
        if meta.get('n_chunks') == len(chunks) and meta.get('model') == C.EMB_MODEL:
            print('[dense] sudah ada: %s' % C.DENSE_EMB)
            return np.load(C.DENSE_EMB)
    t0 = time.time()
    encoder = DenseEncoder(device=device)
    emb = encoder.encode([c['text'] for c in chunks], 'passage: ',
                         batch_size=batch_size, show_progress=True)
    emb = emb.astype(np.float32)
    C.VECTORDB.mkdir(parents=True, exist_ok=True)
    np.save(C.DENSE_EMB, emb)
    C.DENSE_META.write_text(json.dumps(
        {'n_chunks': len(chunks), 'model': C.EMB_MODEL, 'dim': int(emb.shape[1])},
        ensure_ascii=False), encoding='utf-8')
    print('[dense] %s dalam %.1f dtk' % (emb.shape, time.time() - t0))
    return emb


def main():
    ap = argparse.ArgumentParser(description='Bangun indeks BM25 + dense untuk RAG')
    ap.add_argument('--force', action='store_true', help='bangun ulang walau sudah ada')
    ap.add_argument('--device', default=None, help="cuda atau cpu")
    ap.add_argument('--no-dense', action='store_true', help='hanya indeks BM25')
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()

    C.ensure_directories()
    chunks = load_chunks()
    print('[index] %d chunk dimuat' % len(chunks))
    build_bm25(chunks, force=args.force)
    if not args.no_dense:
        build_dense(chunks, force=args.force, device=args.device,
                    batch_size=args.batch_size)


if __name__ == '__main__':
    main()
