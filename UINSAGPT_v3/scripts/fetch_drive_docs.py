"""Tahap 0 v3 (bagian 2): unduh dokumen Google Drive lalu masukkan ke korpus.

  python scripts/fetch_drive_docs.py --seed-file urllist.txt --merge

Daftar URL dari berkas teks difilter: hanya tautan Google Drive yang diambil.
Berkas diunduh dengan gdown, teksnya diekstrak (PDF / DOCX / teks biasa),
lalu digabung ke `data/raw/uinsa_scraped_raw.csv` bersama halaman UINSA
yang dikumpulkan `scripts/crawl_async.py`.

Butuh: pip install gdown pypdf
"""

import argparse
import io
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from src import config as C  # noqa: E402
from src.scraper import extract_pdf_text, merge_rows, read_seed_file  # noqa: E402

DRIVE_RE = re.compile(r'drive\.google\.com', re.I)
FILE_ID_RE = re.compile(r'/file/d/([A-Za-z0-9_-]{10,})')
WORD_RE = re.compile(r'<w:p[ >]', re.I)
TEXT_RE = re.compile(r'<[^>]+>')


def docx_text(path):
    """Ambil teks dari .docx tanpa dependensi python-docx."""
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read('word/document.xml').decode('utf-8', errors='ignore')
    except Exception:
        return ''
    xml = re.sub(r'</w:p>', '\n', xml)
    return ' '.join(TEXT_RE.sub(' ', xml).split())


def plain_text(path):
    """Ambil teks dari berkas teks biasa."""
    return ' '.join(path.read_text(encoding='utf-8', errors='ignore').split())


def ekstrak_teks(path):
    """Teks dari berkas yang diunduh, ditentukan dari isi (bukan ekstensi).

    gdown menyimpan berkas tanpa ekstensi, jadi jenisnya dibaca dari magic
    bytes: %PDF untuk PDF, PK.. untuk docx/zip, sisanya teks biasa.
    """
    data = path.read_bytes()
    if data[:4] == b'%PDF':
        return extract_pdf_text(data)
    if data[:2] == b'PK':
        return docx_text(path)
    return ' '.join(data.decode('utf-8', errors='ignore').split())


def unduh(url, dest_dir, retries=2):
    """Unduh satu berkas Drive; balikan (path, pesan_error).

    gdown kadang gagal pada URL '/view'; dicoba lagi memakai id file-nya
    langsung. Berkas privat akan gagal (butuh login) dan dilewati.
    """
    try:
        import gdown
    except ImportError:
        return None, 'gdown belum terpasang: pip install gdown'

    dest_dir.mkdir(parents=True, exist_ok=True)
    pesan = 'gagal mengunduh'
    for attempt in range(retries + 1):
        out = dest_dir / ('dokumen_%d_%d' % (int(time.time()), attempt))
        for kwargs in ({'url': url}, {'id': FILE_ID_RE.search(url).group(1)}):
            if not kwargs.get('id') and 'id' in kwargs:
                continue
            try:
                hasil = gdown.download(output=str(out), quiet=True, **kwargs)
            except Exception as e:
                pesan = str(e)[:120]
                continue
            if hasil and Path(hasil).exists():
                if Path(hasil).stat().st_size > 0:
                    return Path(hasil), None
                Path(hasil).unlink(missing_ok=True)
            pesan = 'gagal mengunduh'
        time.sleep(2)
    return None, pesan


def main():
    ap = argparse.ArgumentParser(description='Unduh dokumen Google Drive ke korpus')
    ap.add_argument('--seed-file', default='urllist.txt')
    ap.add_argument('--out', default=str(C.RAW_CSV))
    ap.add_argument('--work-dir', default='data/raw/drive')
    ap.add_argument('--merge', action='store_true',
                    help='gabungkan ke korpus lama (default: ya)')
    ap.add_argument('--no-merge', dest='merge', action='store_false')
    ap.set_defaults(merge=True)
    ap.add_argument('--limit', type=int, default=None,
                    help='batasi jumlah tautan yang diproses')
    args = ap.parse_args()

    C.ensure_directories()
    urls = [u for u in read_seed_file(args.seed_file) if DRIVE_RE.search(u)]
    if args.limit:
        urls = urls[:args.limit]
    print('tautan Google Drive ditemukan:', len(urls))

    work = Path(args.work_dir)
    rows = []
    gagal = 0
    for i, url in enumerate(urls, start=1):
        path, err = unduh(url, work)
        if path is None:
            gagal += 1
            print('[%d/%d] GAGAL %s (%s)' % (i, len(urls), url, err))
            continue
        teks = ekstrak_teks(path)
        if not teks or len(teks.split()) < 40:
            gagal += 1
            print('[%d/%d] kosong: %s (%s)' % (i, len(urls), path.name, url))
            path.unlink(missing_ok=True)
            continue
        rows.append({'url': url, 'teks': teks,
                     'tanggal_scrape': time.strftime('%Y-%m-%d')})
        print('[%d/%d] ok: %s (%d karakter)' % (i, len(urls), path.name, len(teks)))
        path.unlink(missing_ok=True)

    print('\nberhasil: %d, gagal: %d' % (len(rows), gagal))
    if not rows:
        print('tidak ada dokumen yang bisa ditambahkan')
        return

    import pandas as pd

    if args.merge:
        semua = merge_rows(args.out, rows)
    else:
        semua = rows
    pd.DataFrame(semua).to_csv(args.out, index=False, encoding='utf-8')
    print('korpus -> %s (total %d dokumen)' % (args.out, len(semua)))


if __name__ == '__main__':
    main()
