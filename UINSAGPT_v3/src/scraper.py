"""Scraper asinkron paralel untuk situs UINSA.

Tahap 0 blueprint: mengambil halaman portal UINSA. Memakai aiohttp dengan
worker pool sehingga banyak halaman diambil bersamaan, tetap menghormati
robots.txt dan memberi jeda antar request.

Catatan penting: uinsa.ac.id memblokir User-Agent non-browser dengan 403.
UA di `config.HEADERS` karena itu menyerupai browser (identitas crawler
ditambahkan di akhir string).
"""

import asyncio
import re
import time
import urllib.robotparser as rp
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd

from . import config as C

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None

try:
    import trafilatura
except ImportError:  # pragma: no cover
    trafilatura = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

LINK_RE = re.compile(r'href=["\']?([^"\' >]+)', re.I)
LOC_RE = re.compile(r'<loc>\s*([^<\s]+)\s*</loc>', re.I)
SKIP_EXT = ('.css', '.js', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.ico', '.woff',
            '.woff2', '.ttf', '.eot', '.mp4', '.mp3', '.zip', '.rar', '.xml', '.json')


def host_allowed(url: str) -> bool:
    """True bila host berada dalam daftar subdomain UINSA yang diizinkan."""
    host = urlparse(url).netloc.lower().split(':')[0]
    return any(host == s or host.endswith('.' + s) for s in C.ALLOWED_HOST_SUFFIXES)


def extract_text(html: str) -> str:
    """Ambil teks utama halaman; pakai trafilatura bila tersedia."""
    if trafilatura is not None:
        try:
            text = trafilatura.extract(html, include_tables=True)
            if text:
                return text
        except Exception:
            pass
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'noscript']):
            tag.decompose()
        return ' '.join(soup.get_text(' ').split())
    except Exception:
        return re.sub(r'<[^>]+>', ' ', html)


class RobotsCache:
    """Cache parser robots.txt per host.

    robots.txt diambil lewat sesi yang sama dengan request halaman, memakai
    User-Agent yang sama. urllib bawaan memakai UA generik yang diblokir
    beberapa situs (403) dan membuat seluruh crawling berhenti.
    """

    def __init__(self):
        self._parsers = {}

    async def can_fetch(self, session, url: str) -> bool:
        host = urlparse(url).netloc
        if host not in self._parsers:
            self._parsers[host] = await self._load(session, host)
        parser = self._parsers[host]
        if parser is None:
            return True
        try:
            return parser.can_fetch('UINSA-GPT-Bot', url)
        except Exception:
            return True

    async def _load(self, session, host):
        parser = rp.RobotFileParser()
        parser.set_url('https://' + host + '/robots.txt')
        try:
            async with session.get(parser.url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                if resp.status >= 400:
                    # RFC 9309: saat robots.txt tidak tersedia (4xx/5xx) crawling
                    # diperbolehkan. 403 di sini hanya muncul karena User-Agent.
                    return None
                body = await resp.text(errors='ignore')
        except Exception:
            return None
        parser.parse(body.splitlines())
        return parser


def read_seed_file(path):
    """Baca daftar URL dari berkas teks; baris kosong/komentar dilewati.

    URL yang tidak berawalan http (mis. 'drive.google.com/...') otomatis
    diberi awalan https://.
    """
    urls = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        u = line.strip()
        if not u or u.startswith('#'):
            continue
        if not u.lower().startswith(('http://', 'https://')):
            u = 'https://' + u
        urls.append(u)
    return urls


def extract_pdf_text(data: bytes) -> str:
    """Ambil teks dari berkas PDF (pypdf). Kosong bila pypdf tak terpasang."""
    if PdfReader is None:
        return ''
    try:
        import io

        reader = PdfReader(io.BytesIO(data))
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or '')
            except Exception:
                continue
        return ' '.join(' '.join(parts).split())
    except Exception:
        return ''


async def _fetch(session, url, robots, semaphore, delay):
    """Ambil satu halaman; kembalikan (url, teks atau None, links)."""
    async with semaphore:
        if not await robots.can_fetch(session, url):
            return url, None, []
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status != 200:
                    return url, None, []
                ctype = resp.headers.get('Content-Type', '').lower()
                if 'application/pdf' in ctype or url.lower().endswith('.pdf'):
                    text = extract_pdf_text(await resp.read())
                    await asyncio.sleep(delay)
                    return url, (text or None), []
                if 'html' not in ctype:
                    return url, None, []
                html = await resp.text(errors='ignore')
        except Exception:
            return url, None, []

        text = extract_text(html)
        if not text or len(text.split()) < 40:
            return url, None, []
        links = []
        for m in LINK_RE.findall(html):
            link = urljoin(url, m).split('#')[0]
            if link.lower().endswith(SKIP_EXT):
                continue
            links.append(link)
        await asyncio.sleep(delay)
        return url, text, links


async def _sitemap_urls(session, host, limit=500):
    """Ambil daftar URL dari sitemap.xml (situs UINSA menyediakannya)."""
    found = []
    for path in ('/sitemap_index.xml', '/sitemap.xml'):
        try:
            async with session.get('https://' + host + path,
                                   timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status != 200:
                    continue
                body = await resp.text(errors='ignore')
        except Exception:
            continue
        for loc in LOC_RE.findall(body):
            if loc.lower().endswith(SKIP_EXT):
                continue
            if host_allowed(loc):
                found.append(loc)
        if found:
            break
        found = found[:limit]
    return found[:limit]


async def crawl_async(seeds=None, max_pages: int = None, delay: float = None,
                      concurrency: int = None, out_csv=None, use_sitemap: bool = True,
                      merge: bool = False):
    """Jelajahi situs secara asinkron dan tulis hasilnya ke CSV.

    ``merge=True`` menggabungkan hasil baru ke CSV lama (konten per URL
    terbaru menggantikan yang lama), sehingga korpus yang sudah ada tidak
    hilang saat menambah daftar URL baru.
    """
    if aiohttp is None:
        raise RuntimeError('aiohttp belum terpasang: pip install aiohttp')

    seeds = list(seeds or C.SEED_URLS)
    max_pages = C.MAX_PAGES if max_pages is None else max_pages
    delay = C.CRAWL_DELAY if delay is None else delay
    concurrency = C.CONCURRENCY if concurrency is None else concurrency
    out_csv = out_csv or C.RAW_CSV

    robots = RobotsCache()
    seen, queue, rows = set(), list(seeds), []

    async with aiohttp.ClientSession(headers=C.HEADERS) as session:
        if use_sitemap:
            for seed in seeds:
                host = urlparse(seed).netloc
                for u in await _sitemap_urls(session, host):
                    if u not in seen:
                        queue.append(u)

        semaphore = asyncio.Semaphore(concurrency)

        while queue and len(rows) < max_pages:
            batch = []
            while queue and len(batch) < concurrency:
                u = queue.pop(0)
                if u in seen or not host_allowed(u):
                    continue
                seen.add(u)
                batch.append(u)
            if not batch:
                break
            results = await asyncio.gather(*[
                _fetch(session, u, robots, semaphore, delay) for u in batch
            ])
            for url, text, links in results:
                if text:
                    rows.append({'url': url, 'teks': text,
                                 'tanggal_scrape': time.strftime('%Y-%m-%d')})
                for link in links:
                    if host_allowed(link) and link not in seen:
                        queue.append(link)

    C.ensure_directories()
    if merge:
        rows = merge_rows(out_csv, rows)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding='utf-8')
    return len(rows)


def merge_rows(out_csv, new_rows):
    """Gabungkan baris baru ke CSV lama; URL sama diganti isinya."""
    out_csv = Path(out_csv)
    gabung = {}
    if out_csv.exists():
        try:
            lama = pd.read_csv(out_csv, encoding='utf-8')
            for r in lama.to_dict('records'):
                if r.get('url'):
                    gabung[r['url']] = r
        except Exception as e:
            print('[scraper] CSV lama tidak terbaca (%s), mulai dari kosong' % e)
    for r in new_rows:
        gabung[r['url']] = r
    return list(gabung.values())


def crawl(**kwargs):
    """Wrapper sinkron untuk dipakai dari skrip/CLI."""
    return asyncio.run(crawl_async(**kwargs))
