"""Retriever hybrid UINSAGPT v3: BM25 (leksikal) + dense E5 (semantik) + RRF.

Blueprint Tahap 2: skor BM25 dan dense digabung dengan Reciprocal Rank
Fusion, bukan penjumlahan skor, supaya kedua metode tidak saling meniadakan.
"""

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from . import config as C
from .text_cleaner import tokenize

BM25_K1 = 1.5
BM25_B = 0.75
DENSE_BATCH = 64
DENSE_DIM = 384
BM25_INDEX_VERSION = 3   # naik bila cara tokenisasi indeks berubah


def doc_tokens(chunk) -> list:
    """Token untuk indeks BM25: judul diulang agar judul halaman berbobot lebih.

    Halaman UINSA hampir selalu memuat nama "UINSA" di badan teks, sehingga
    pertanyaan tentang profil kampus kalah dari artikel repository yang
    mengulang kata itu banyak kali. Pengulangan judul membantu Promote chunk
    yang judulnya cocok dengan pertanyaan.
    """
    title = chunk.get('title') or ''
    return tokenize((title + ' ') * C.BM25_TITLE_BOOST + chunk['text'])


# ------------------------------------------------------------------ chunks --
def load_chunks(path=None) -> list:
    """Baca corpus chunk (JSONL) dari disk."""
    path = Path(path or C.CHUNKS_JSONL)
    chunks = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def save_chunks(chunks, path=None) -> None:
    path = Path(path or C.CHUNKS_JSONL)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')


# -------------------------------------------------------------------- BM25 --
class BM25Index:
    """BM25Okapi yang dihitung dengan matriks sparse (jauh lebih cepat)."""

    def __init__(self, docs_tokens=None):
        self.vocab = {}
        self.idf = None
        self.A = None            # tf / (tf + K_d), CSR (docs x vocab)
        self.n_docs = 0
        if docs_tokens is not None:
            self.fit(docs_tokens)

    def fit(self, docs_tokens):
        from scipy.sparse import csr_matrix

        vocab = {}
        indptr, indices, data = [0], [], []
        lengths = np.zeros(len(docs_tokens), dtype=np.float32)
        for i, toks in enumerate(docs_tokens):
            counts = {}
            for t in toks:
                j = vocab.get(t)
                if j is None:
                    j = len(vocab)
                    vocab[t] = j
                counts[j] = counts.get(j, 0) + 1
            lengths[i] = len(toks)
            for j, c in counts.items():
                indices.append(j)
                data.append(c)
            indptr.append(len(indices))

        n_vocab = len(vocab)
        tf = csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices),
                         np.asarray(indptr)),
                        shape=(len(docs_tokens), n_vocab))

        self.n_docs = len(docs_tokens)
        df = np.asarray((tf > 0).sum(axis=0)).ravel().astype(np.float32)
        self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        avgdl = float(lengths.mean()) if len(lengths) else 1.0
        K = BM25_K1 * (1 - BM25_B + BM25_B * lengths / max(avgdl, 1e-6))
        K = K.astype(np.float32)

        # A[d, t] = tf / (tf + K_d); suku dengan tf=0 bernilai 0.
        rows = np.repeat(np.arange(len(docs_tokens)), np.diff(tf.indptr))
        vals = tf.data / (tf.data + K[rows])
        self.A = csr_matrix((vals, tf.indices, tf.indptr), shape=tf.shape)
        self.vocab = vocab
        self.n_docs = len(docs_tokens)
        return self

    def get_scores(self, query: str) -> np.ndarray:
        """Skor BM25 untuk satu pertanyaan (vektor panjang n_docs)."""
        if self.A is None:
            raise RuntimeError('Indeks BM25 belum dibangun')
        terms = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not terms:
            return np.zeros(self.n_docs, dtype=np.float32)
        sub = self.A[:, terms].toarray()
        w = self.idf[terms]
        return (sub * w).sum(axis=1) * (BM25_K1 + 1)

    def get_scores_batch(self, queries):
        """Skor BM25 untuk banyak pertanyaan sekaligus."""
        if self.A is None:
            raise RuntimeError('Indeks BM25 belum dibangun')
        cols, weights = [], []
        for q in queries:
            terms = sorted({self.vocab[t] for t in tokenize(q) if t in self.vocab})
            cols.append(terms)
            weights.append(self.idf[terms] if terms else np.zeros(0, dtype=np.float32))
        all_terms = sorted({t for ts in cols for t in ts})
        if not all_terms:
            return np.zeros((len(queries), self.n_docs), dtype=np.float32)
        pos = {t: i for i, t in enumerate(all_terms)}
        sub = self.A[:, all_terms].toarray()          # (docs x terms)
        out = np.zeros((len(queries), self.n_docs), dtype=np.float32)
        for r, terms in enumerate(cols):
            if not terms:
                continue
            idx = [pos[t] for t in terms]
            out[r] = (sub[:, idx] * weights[r]).sum(axis=1) * (BM25_K1 + 1)
        return out

    def save(self, path=None):
        path = Path(path or C.BM25_INDEX)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({'version': BM25_INDEX_VERSION, 'vocab': self.vocab,
                         'idf': self.idf, 'A': self.A, 'n_docs': self.n_docs},
                        f, protocol=4)

    @classmethod
    def load(cls, path=None):
        path = Path(path or C.BM25_INDEX)
        with open(path, 'rb') as f:
            d = pickle.load(f)
        if d.get('version') != BM25_INDEX_VERSION:
            raise ValueError('versi indeks BM25 berbeda, bangun ulang')
        obj = cls()
        obj.vocab = d['vocab']
        obj.idf = d['idf']
        obj.A = d['A']
        obj.n_docs = d['n_docs']
        return obj


# ------------------------------------------------------------------- dense --
class DenseEncoder:
    """Embedding E5 multimodal (multilingual-e5-small) dengan prefix query/passage."""

    def __init__(self, model_name=None, device=None):
        self.model_name = model_name or C.EMB_MODEL
        self.device = device or C.device()
        self._model = None
        if self.device == 'cpu':
            # Tanpa ini torch memakai satu inti saja dan embedding 40 ribu
            # chunk memakan waktu jauh lebih lama.
            import torch

            torch.set_num_threads(max(1, (os.cpu_count() or 4)))

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts, prefix, batch_size=DENSE_BATCH, show_progress=True):
        payload = [prefix + t for t in texts]
        return self.model.encode(payload, normalize_embeddings=True,
                                  batch_size=batch_size, show_progress_bar=show_progress)

    def encode_queries(self, queries, batch_size=DENSE_BATCH, show_progress=False):
        return self.encode(queries, 'query: ', batch_size=batch_size,
                           show_progress=show_progress)


# --------------------------------------------------------------- retriever --
class HybridRetriever:
    """Pencarian hybrid: BM25 + dense E5, digabung dengan RRF."""

    def __init__(self, chunks=None, chunks_path=None, use_dense=True, device=None,
                 bm25=None, dense_emb=None, encoder=None, build_dense=True,
                 persist=True):
        self.chunks = chunks if chunks is not None else load_chunks(chunks_path)
        self.texts = [c['text'] for c in self.chunks]
        self.use_dense = use_dense
        self.persist = persist

        if bm25 is not None:
            self.bm25 = bm25
        elif C.BM25_INDEX.exists():
            try:
                self.bm25 = BM25Index.load()
            except ValueError:
                self.bm25 = None
            if self.bm25 is not None and self.bm25.n_docs != len(self.chunks):
                print('[bm25] jumlah chunk berubah, indeks dibangun ulang')
                self.bm25 = None
        if self.bm25 is None:
            t0 = time.time()
            self.bm25 = BM25Index().fit([doc_tokens(c) for c in self.chunks])
            if self.persist:
                self.bm25.save()
            print('[bm25] dibangun dalam %.1f dtk' % (time.time() - t0))

        self.encoder = encoder
        self.E = None
        if use_dense:
            if dense_emb is not None:
                self.E = dense_emb
            else:
                self.E = self._load_or_build_dense(build_dense)

    # -- dense ------------------------------------------------------------
    def _load_or_build_dense(self, build=True):
        if C.DENSE_EMB.exists() and C.DENSE_META.exists():
            meta = json.loads(C.DENSE_META.read_text(encoding='utf-8'))
            if meta.get('n_chunks') == len(self.texts) and \
                    meta.get('model') == C.EMB_MODEL:
                emb = np.load(C.DENSE_EMB)
                if emb.shape[0] == len(self.texts):
                    print('[dense] memakai embedding tersimpan %s' % (emb.shape,))
                    return emb
        if not build:
            return None
        if self.encoder is None:
            self.encoder = DenseEncoder()
        t0 = time.time()
        print('[dense] menghitung embedding %d chunk (CPU bila perlu)...' % len(self.texts))
        emb = self.encoder.encode(self.texts, 'passage: ', show_progress=True)
        if self.persist:
            C.VECTORDB.mkdir(parents=True, exist_ok=True)
            np.save(C.DENSE_EMB, emb.astype(np.float32))
            C.DENSE_META.write_text(json.dumps(
                {'n_chunks': len(self.texts), 'model': C.EMB_MODEL,
                 'dim': int(emb.shape[1])}, ensure_ascii=False), encoding='utf-8')
        print('[dense] selesai dalam %.1f dtk' % (time.time() - t0))
        return emb.astype(np.float32)

    # -- pencarian ---------------------------------------------------------
    def _fuse(self, bm25_scores, dense_scores, k, rrf_k=None):
        """RRF: skor = sum(1 / (k + rank_r)) dengan rank dimulai dari 1."""
        rrf_k = C.RRF_K if rrf_k is None else rrf_k
        n = len(self.chunks)
        rrf = np.zeros(n, dtype=np.float32)
        bm25_rank = np.full(n, -1, dtype=np.int32)
        dense_rank = np.full(n, -1, dtype=np.int32)

        order = np.argsort(-bm25_scores)[:k]
        for r, idx in enumerate(order, start=1):
            rrf[idx] += 1.0 / (rrf_k + r)
            bm25_rank[idx] = r

        if dense_scores is not None:
            order = np.argsort(-dense_scores)[:k]
            for r, idx in enumerate(order, start=1):
                rrf[idx] += 1.0 / (rrf_k + r)
                dense_rank[idx] = r

        top = np.argsort(-rrf)[:k]
        out = []
        for idx in top:
            out.append({
                'chunk': self.chunks[idx],
                'index': int(idx),
                'score': float(rrf[idx]),
                'bm25_score': float(bm25_scores[idx]),
                'dense_score': float(dense_scores[idx]) if dense_scores is not None else 0.0,
                'bm25_rank': int(bm25_rank[idx]),
                'dense_rank': int(dense_rank[idx]),
            })
        return out

    def search(self, question: str, k: int = None):
        k = C.TOP_K_RETRIEVE if k is None else k
        bm25_scores = self.bm25.get_scores(question)
        dense_scores = None
        if self.use_dense and self.E is not None:
            if self.encoder is None:
                self.encoder = DenseEncoder()
            qe = self.encoder.encode_queries([question])[0]
            dense_scores = (self.E @ qe).astype(np.float32)
        return self._fuse(bm25_scores, dense_scores, k)

    def search_batch(self, questions, k: int = None):
        k = C.TOP_K_RETRIEVE if k is None else k
        bm25_scores = self.bm25.get_scores_batch(questions)
        dense_scores = None
        if self.use_dense and self.E is not None:
            if self.encoder is None:
                self.encoder = DenseEncoder()
            qe = self.encoder.encode_queries(list(questions), show_progress=False)
            dense_scores = (qe @ self.E.T).astype(np.float32)

        results = []
        for r in range(len(questions)):
            results.append(self._fuse(bm25_scores[r],
                                      dense_scores[r] if dense_scores is not None else None,
                                      k))
        return results
