"""Tahap 0 v3: crawler asinkron paralel untuk situs UINSA.

  python scripts/crawl_async.py --max-pages 800 --concurrency 8
  python scripts/crawl_async.py --seed-file urllist.txt --merge

Menulis data/raw/uinsa_scraped_raw.csv, lalu diproses lebih lanjut oleh
scripts/build_chunks.py (Tahap 1).

Opsi `--seed-file` membaca daftar URL dari berkas teks (satu URL per baris)
dan `--merge` menggabungkan hasilnya ke korpus lama, sehingga menambah
halaman baru tidak menghapus data yang sudah ada.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.scraper import crawl, read_seed_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Crawler asinkron portal UINSA')
    ap.add_argument('--max-pages', type=int, default=C.MAX_PAGES)
    ap.add_argument('--concurrency', type=int, default=C.CONCURRENCY)
    ap.add_argument('--delay', type=float, default=C.CRAWL_DELAY)
    ap.add_argument('--seeds', type=str, nargs='*', default=C.SEED_URLS)
    ap.add_argument('--seed-file', type=str, default=None,
                    help='berkas teks berisi daftar URL (satu per baris)')
    ap.add_argument('--merge', action='store_true',
                    help='gabungkan ke korpus lama, jangan menimpa')
    ap.add_argument('--no-sitemap', action='store_true',
                    help='jangan baca sitemap.xml, hanya ikuti tautan di halaman')
    ap.add_argument('--out', type=str, default=str(C.RAW_CSV))
    args = ap.parse_args()

    C.ensure_directories()
    seeds = list(args.seeds)
    if args.seed_file:
        seeds = read_seed_file(args.seed_file)
        print('seed dari %s: %d URL' % (args.seed_file, len(seeds)))
    n = crawl(seeds=seeds, max_pages=args.max_pages, delay=args.delay,
              concurrency=args.concurrency, out_csv=args.out,
              use_sitemap=not args.no_sitemap, merge=args.merge)
    print('Halaman tersimpan:', n, '->', args.out)


if __name__ == '__main__':
    main()
