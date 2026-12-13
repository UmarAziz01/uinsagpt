"""Pemecahan dokumen menjadi chunk 500-700 karakter dengan overlap 100 karakter.

Sesuai blueprint Tahap 1 (Semantic Chunking). Potongan dibuat sadar-kalimat
supaya kalimat yang tergotong tidak kehilangan konteksnya.
"""

from . import config as C
from .text_cleaner import normalize_ws, split_sentences


def _pack_sentences(sentences, min_chars, max_chars, overlap_chars):
    """Gabungkan kalimat menjadi potongan dengan batas karakter dan overlap."""
    chunks, cur = [], []
    cur_len = 0

    def flush():
        nonlocal cur, cur_len
        if not cur:
            return
        text = ' '.join(cur).strip()
        if len(text) >= min_chars:
            chunks.append(text)
        # Carryover: potong ekor untuk jadi overlap potongan berikutnya.
        tail, tail_len = [], 0
        for sent in reversed(cur):
            if tail_len + len(sent) + 1 > overlap_chars:
                break
            tail.insert(0, sent)
            tail_len += len(sent) + 1
        cur = list(tail)
        cur_len = tail_len

    for sent in sentences:
        n = len(sent) + 1
        if cur and cur_len + n > max_chars:
            flush()
        cur.append(sent)
        cur_len += n
        if cur_len >= min_chars:
            flush()

    if cur:
        text = ' '.join(cur).strip()
        if len(text) >= min_chars:
            chunks.append(text)
    return chunks


def chunk_text(text: str, min_chars: int = None, max_chars: int = None,
               overlap_chars: int = None) -> list:
    """Pecah teks bersih menjadi chunk 500-700 karakter (overlap 100)."""
    min_chars = C.CHUNK_MIN_CHARS if min_chars is None else min_chars
    max_chars = C.CHUNK_MAX_CHARS if max_chars is None else max_chars
    overlap_chars = C.CHUNK_OVERLAP_CHARS if overlap_chars is None else overlap_chars

    text = normalize_ws(text)
    if not text:
        return []

    sentences = split_sentences(text)
    chunks = _pack_sentences(sentences, min_chars, max_chars, overlap_chars)

    # Dokumen pendek (mis. satu halaman mata kuliah) tidak boleh hilang:
    # tanpa ini isi korteks itu lenyap dari korpus.
    if not chunks and len(text) >= 40:
        chunks = [text]

    # Kalimat tunggal yang terlalu panjang (mis. tabel) dipotong keras.
    out = []
    for c in chunks:
        if len(c) <= max_chars:
            out.append(c)
            continue
        for i in range(0, len(c), max_chars - overlap_chars):
            piece = c[i:i + max_chars]
            if len(piece) >= min_chars:
                out.append(piece)
    return out


def guess_category(text: str, title: str = '', url: str = '') -> str:
    """Label kategori chunk dari kata kunci (16 kategori dokumen rencana)."""
    hay = (title + ' ' + text[:1200]).lower()
    scores = {}
    for cat, keys in C.CATEGORY_KEYWORDS.items():
        scores[cat] = sum(hay.count(k) for k in keys)
    url_low = (url or '').lower()
    for key, cat in URL_HINTS:
        if key in url_low:
            scores[cat] = scores.get(cat, 0) + 3
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        return 'Kontak dan media resmi'
    return best


URL_HINTS = [
    ('pmb', 'Penerimaan mahasiswa baru'),
    ('ukt', 'UKT dan biaya'),
    ('beasiswa', 'Beasiswa'),
    ('skripsi', 'Skripsi dan kelulusan'),
    ('wisuda', 'Skripsi dan kelulusan'),
    ('yudisium', 'Skripsi dan kelulusan'),
    ('perpus', 'Fasilitas'),
    ('perpustakaan', 'Fasilitas'),
    ('asrama', 'Fasilitas'),
    ('laboratorium', 'Fasilitas'),
    ('klinik', 'Fasilitas'),
    ('lppm', 'Penelitian dan pengabdian'),
    ('kkn', 'Penelitian dan pengabdian'),
    ('ppl', 'Penelitian dan pengabdian'),
    ('prodi', 'Program studi'),
    ('fakultas', 'Fakultas'),
    ('pascasarjana', 'Pascasarjana'),
    ('rektor', 'Pimpinan dan organisasi'),
    ('alamat', 'Lokasi dan kampus'),
    ('lokasi', 'Lokasi dan kampus'),
    ('kontak', 'Kontak dan media resmi'),
    ('kampus', 'Lokasi dan kampus'),
    ('repository', 'Penelitian dan pengabdian'),
    ('jurnal', 'Penelitian dan pengabdian'),
    ('islamica', 'Penelitian dan pengabdian'),
    ('digilib', 'Penelitian dan pengabdian'),
    ('jiis', 'Penelitian dan pengabdian'),
    ('ppid', 'Kontak dan media resmi'),
]
