"""Tahap 0 v3: crawler asinkron paralel untuk situs UINSA.

  python scripts/crawl_async.py --max-pages 800 --concurrency 8

Menulis data/raw/uinsa_scraped_raw.csv, lalu diproses lebih lanjut oleh
scripts/build_chunks.py (Tahap 1).

Catatan: korpus yang dipakai pada v3 ini hasil crawling sebelumnya, jadi
perintah ini hanya perlu dijalankan bila korpus ingin disegarkan.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.scraper import crawl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Crawler asinkron portal UINSA')
    ap.add_argument('--max-pages', type=int, default=C.MAX_PAGES)
    ap.add_argument('--concurrency', type=int, default=C.CONCURRENCY)
    ap.add_argument('--delay', type=float, default=C.CRAWL_DELAY)
    ap.add_argument('--seeds', type=str, nargs='*', default=C.SEED_URLS)
    ap.add_argument('--no-sitemap', action='store_true',
                    help='jangan baca sitemap.xml, hanya ikuti tautan di halaman')
    ap.add_argument('--out', type=str, default=str(C.RAW_CSV))
    args = ap.parse_args()

    C.ensure_directories()
    n = crawl(seeds=args.seeds, max_pages=args.max_pages, delay=args.delay,
              concurrency=args.concurrency, out_csv=args.out,
              use_sitemap=not args.no_sitemap)
    print('Halaman tersimpan:', n, '->', args.out)


if __name__ == '__main__':
    main()
