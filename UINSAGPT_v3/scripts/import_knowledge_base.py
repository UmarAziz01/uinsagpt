"""Impor knowledge base QA (CSV) menjadi sumber dataset SFT.

Knowledge base CSV berisi kolom: id, kategori, pertanyaan, jawaban, sumber,
last_updated, pertanyaan_clean, jawaban_clean. Skrip ini mengubahnya ke
dua bentuk:

1. `data/processed/qa_kb.jsonl` - skema yang sama dengan
   `data/processed/qa_curated.jsonl`, dipakai `scripts/build_qa_sft.py`
   sebagai sumber QA tambahan.
2. `data/raw/kb_corpus.csv` - satu dokumen per pasangan tanya-jawab dengan
   URL `kb://<id>`, supaya knowledge base menjadi sumber korpus tersendiri
   dan bisa diambil retriever, bukan hanya teks jawaban.

  python scripts/import_knowledge_base.py
  python scripts/import_knowledge_base.py --csv lain.csv --out qa_kb.jsonl
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402

DEFAULT_CSV = C.PROCESSED / 'knowledge_base.csv'
DEFAULT_OUT = C.PROCESSED / 'qa_kb.jsonl'
DEFAULT_CORPUS_OUT = C.RAW / 'kb_corpus.csv'
TANGGAL = '2026-12-13'

_STOP = {'yang', 'dan', 'di', 'dari', 'untuk', 'pada', 'dengan', 'itu', 'ini',
         'atau', 'adalah', 'dalam', 'sebagai', 'oleh', 'akan', 'tidak', 'juga',
         'bagi', 'agar', 'sudah', 'telah', 'lebih', 'ke', 'pun', 'saja', 'bisa',
         'buat', 'yaitu', 'karena', 'kata', 'serta', 'telah', 'masih', 'hanya',
         'dapat', 'bagi', 'sangat', 'semua', 'pada', 'banyak', 'antara'}

# Petakan kategori knowledge base ke 16 kategori blueprint.
PETA_KATEGORI = {
    'profil': 'Profil dan sejarah',
    'sejarah': 'Profil dan sejarah',
    'visi': 'Profil dan sejarah',
    'misi': 'Profil dan sejarah',
    'tagline': 'Profil dan sejarah',
    'tujuan': 'Profil dan sejarah',
    'dasar hukum': 'Profil dan sejarah',
    'pimpinan': 'Pimpinan dan organisasi',
    'organisasi': 'Pimpinan dan organisasi',
    'struktur': 'Pimpinan dan organisasi',
    'kelembagaan': 'Pimpinan dan organisasi',
    'lembaga': 'Pimpinan dan organisasi',
    'biro': 'Pimpinan dan organisasi',
    'lokasi': 'Lokasi dan kampus',
    'kampus': 'Lokasi dan kampus',
    'prodi': 'Program studi',
    'program studi': 'Program studi',
    'fakultas': 'Fakultas',
    'pascasarjana': 'Pascasarjana',
    'pmb': 'Penerimaan mahasiswa baru',
    'mahasiswa baru': 'Penerimaan mahasiswa baru',
    'mahasiswa semester awal': 'Penerimaan mahasiswa baru',
    'ukt': 'UKT dan biaya',
    'pembayaran': 'UKT dan biaya',
    'keuangan': 'UKT dan biaya',
    'beasiswa': 'Beasiswa',
    'mbkm': 'Beasiswa',
    'akademik': 'Layanan akademik',
    'perkuliahan': 'Layanan akademik',
    'krs': 'Layanan akademik',
    'khs': 'Layanan akademik',
    'nilai': 'Layanan akademik',
    'ujian': 'Layanan akademik',
    'uts': 'Layanan akademik',
    'uas': 'Layanan akademik',
    'kalender': 'Layanan akademik',
    'cuti': 'Layanan akademik',
    'registrasi': 'Layanan akademik',
    'herregistrasi': 'Layanan akademik',
    'transkrip': 'Layanan akademik',
    'pindah prodi': 'Layanan akademik',
    'pindah kampus': 'Layanan akademik',
    'perkuliahan ': 'Layanan akademik',
    'skripsi': 'Skripsi dan kelulusan',
    'tugas akhir': 'Skripsi dan kelulusan',
    'wisuda': 'Skripsi dan kelulusan',
    'yudisium': 'Skripsi dan kelulusan',
    'kelulusan': 'Skripsi dan kelulusan',
    'legalisir': 'Skripsi dan kelulusan',
    'ijazah': 'Skripsi dan kelulusan',
    'kkn': 'Penelitian dan pengabdian',
    'penelitian': 'Penelitian dan pengabdian',
    'pengabdian': 'Penelitian dan pengabdian',
    'kkn': 'Penelitian dan pengabdian',
    'perpustakaan': 'Fasilitas',
    'fasilitas': 'Fasilitas',
    'digital library': 'Fasilitas',
    'pustipd': 'Fasilitas',
    'laboratorium': 'Fasilitas',
    'klinik': 'Fasilitas',
    'ma\'had': 'Fasilitas',
    'mahad': 'Fasilitas',
    'gedung': 'Fasilitas',
    'ruang': 'Fasilitas',
    'mahasiswa': 'Kemahasiswaan',
    'ukm': 'Kemahasiswaan',
    'ormawa': 'Kemahasiswaan',
    'kegiatan': 'Kemahasiswaan',
    'layanan': 'Layanan akademik',
    'sistem informasi': 'Layanan akademik',
    'teknologi': 'Layanan akademik',
    'digital': 'Layanan akademik',
    'myuinsa': 'Layanan akademik',
    'repository': 'Layanan akademik',
    'alumni': 'Kerja sama dan alumni',
    'kerjasama': 'Kerja sama dan alumni',
    'kemitraan': 'Kerja sama dan alumni',
    'kontak': 'Kontak dan media resmi',
    'telepon': 'Kontak dan media resmi',
    'instagram': 'Kontak dan media resmi',
}


def petakan_kategori(kategori, pertanyaan=''):
    """Petakan kategori knowledge base ke 16 kategori blueprint."""
    k = str(kategori or '').strip().lower()
    if k in PETA_KATEGORI:
        return PETA_KATEGORI[k]
    for kunci, nilai in PETA_KATEGORI.items():
        if kunci and kunci in k:
            return nilai
    # fallback: skor keyword kategori blueprint terhadap nama kategori
    terbaik, skor = 'Layanan akademik', 0
    for nama, keywords in C.CATEGORY_KEYWORDS.items():
        s = sum(1 for kw in keywords if kw in k)
        if s > skor:
            terbaik, skor = nama, s
    return terbaik


def _key_terms(text):
    """Istilah khas dari satu klausa: angka, huruf kapital, kata panjang."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'./%-]*", str(text))
    out = []
    for w in words:
        wl = w.lower()
        if len(wl) <= 3 or wl in _STOP:
            continue
        if any(ch.isdigit() for ch in w) or w[0].isupper() or len(wl) >= 7:
            out.append(wl)
    return out[:6]


def derive_key_facts(answer):
    """Kunci fakta dari jawaban: istilah khas tiap klausa, dipisah titik koma.

    Dipakai oleh uji grounding: klausa dianggap tercakup bila minimal 80%
    istilah khasnya muncul di konteks retrieval.
    """
    facts = []
    for klausa in re.split(r'(?<=[.!?])\s+|\s*;\s*', str(answer or '')):
        klausa = klausa.strip()
        if not klausa:
            continue
        terms = _key_terms(klausa)
        if terms:
            facts.append(' '.join(terms))
    return '; '.join(facts)


def build_corpus_csv(samples, out_path=None):
    """Tulis satu dokumen korpus per pasangan tanya-jawab knowledge base.

    URL `kb://<id>` menandai asal dokumen, jadi sumber knowledge base bisa
    dibedakan dari portal resmi saat melihat panel transparansi. Judul
    dokumen memakai pertanyaannya supaya mudah dikenali.
    """
    out_path = Path(out_path or DEFAULT_CORPUS_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['url', 'teks', 'tanggal_scrape', 'kategori'])
        w.writeheader()
        for s in samples:
            teks = ('%s - UINSA Knowledge Base\n%s. %s Sumber: %s. '
                    'Pertanyaan asli: %s.' % (
                        s['pertanyaan'], s['kategori'], s['target_text'],
                        s.get('sumber_nama') or 'knowledge base UINSA',
                        s['pertanyaan']))
            w.writerow({'url': 'kb://%s' % s['id'], 'teks': teks,
                        'tanggal_scrape': TANGGAL, 'kategori': s['kategori']})
    print('[kb] korpus: %d dokumen -> %s' % (len(samples), out_path))
    return out_path


def import_kb(csv_path=None, out_path=None, corpus_out=None, skip_corpus=False):
    """Baca knowledge base CSV dan tulis sebagai jsonl schema qa_curated."""
    csv_path = Path(csv_path or DEFAULT_CSV)
    out_path = Path(out_path or DEFAULT_OUT)
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    samples = []
    for i, r in enumerate(rows):
        pertanyaan = (r.get('pertanyaan') or '').strip()
        jawaban = (r.get('jawaban') or '').strip()
        if not pertanyaan or not jawaban:
            continue
        sumber = (r.get('sumber') or '').strip()
        samples.append({
            'chunk_id': '',
            'kategori': petakan_kategori(r.get('kategori'), pertanyaan),
            'kategori_asli': (r.get('kategori') or '').strip(),
            'tipe': 'pengetahuan',
            'gaya': 'santai',
            'pertanyaan': pertanyaan,
            'input_text': ('Jawab pertanyaan mahasiswa dengan ramah berdasarkan '
                           'konteks UINSA berikut. Pertanyaan: %s' % pertanyaan),
            'target_text': jawaban,
            'kunci_fakta': derive_key_facts(jawaban),
            'sumber_url': '',
            'sumber_nama': sumber,
            'status': 'knowledge base',
            'id': r.get('id') or 'kb_%04d' % i,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    print('[kb] %d/%d baris -> %s' % (len(samples), len(rows), out_path))
    if not skip_corpus:
        build_corpus_csv(samples, corpus_out)
    with open(csv_path, encoding='utf-8-sig') as f:
        n = sum(1 for _ in f) - 1
    print('[kb] sumber: %s (%d baris)' % (csv_path, n))
    return samples


def main():
    ap = argparse.ArgumentParser(description='Impor knowledge base QA ke jsonl')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--corpus-out', default=None,
                    help='file CSV korpus knowledge base')
    ap.add_argument('--no-corpus', action='store_true',
                    help='jangan tulis file korpus')
    args = ap.parse_args()
    import_kb(csv_path=args.csv, out_path=args.out, corpus_out=args.corpus_out,
              skip_corpus=args.no_corpus)


if __name__ == '__main__':
    main()
