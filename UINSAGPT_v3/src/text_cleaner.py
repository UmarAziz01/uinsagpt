"""Pembersihan teks untuk UINSAGPT v3.

Tahap 1 pada blueprint: normalisasi Unicode, buang navigasi/footer yang
mengulang, rapikan spasi, lalu ambil judul dokumen.
"""

import re
import unicodedata

# ---------------------------------------------------------------- normalisasi
_SYMBOL_FIXES = {
    '�': ' ',      # karakter replacement dari decode salah
    '…': '...',
    '–': '-', '—': '-',
    '‘': "'", '’': "'",
    '“': '"', '”': '"',
    ' ': ' ', '​': ' ', ' ': ' ',
    '­': '',
    '﻿': '',
}

# Navigasi/footer yang sama di semua halaman (tema WordPress situs UINSA).
# Potongan ini dibuang agar tidak mendominasi ranking BM25 maupun vektor.
BOILERPLATE_PATTERNS = [
    r'All rights reserved\.?',
    r'Didukung oleh\b[^.]{0,40}?Default(?:\s+Default)?',
    r'\bTag Post\s*:?',
    r'\bCategories\s+Recent Post\b',
    r'\bRecent Post\b',
    r'\bShare this\b',
    r'\bBaca juga\s*:?',
    r'\bRelated Posts?\b',
    r'\bPrivacy Policy\b',
    r'\bDisclaimer\b',
    r'\bCookie\s+Policy\b',
    r'\bHubungi Kami\b',
    r'\bIkuti Kami\b',
    r'\bMenu\s+Home\b',
    r'\bYoutube\s+Instagram\s+Facebook[^A-Za-z]{0,4}Twitter\s+Whatsapp\b',
    r'Facebook-f\s+Twitter\s+Whatsapp\b',
    r'\bNEXT\s+PREV\b',
    r'\bSkip to content\b',
    r'\bNIR\s*:?\s*No\.?\s*\d+',
    r'\bKAK\s*:?\s*No\.?\s*\d+',
    r'\bLayanan Cepat\b',
    r'UIN Sunan Ampel Surabaya\s*[-–]?\s*(?:All rights|PPID)',
]

# Pola yang hanya cocok bila huruf besarnya persis: "Kementerian Agama" (written
# normal in the content) must not be erased because the footer version is jammed.
BOILERPLATE_PATTERNS_EXACT = [
    r'KEMENTERIAN AGAMA',
    r'Default\s+Default',
]

_BOILERPLATE_RE = [re.compile(p, re.IGNORECASE) for p in BOILERPLATE_PATTERNS]
_BOILERPLATE_RE += [re.compile(p) for p in BOILERPLATE_PATTERNS_EXACT]

# Judul halaman selalu diawali "Judul - UINSA" pada hasil scraping.
_TITLE_RE = re.compile(r'^(?P<title>.{5,200}?)\s*-\s*UINSA\b', re.IGNORECASE)

_WS_RE = re.compile(r'\s+')
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")


def fix_unicode(text: str) -> str:
    """NFKC + perbaikan simbol umum (kutip melengkung, em dash, NBSP)."""
    t = unicodedata.normalize('NFKC', str(text))
    for src, dst in _SYMBOL_FIXES.items():
        t = t.replace(src, dst)
    # Sisa konversi Word ke HTML, mis. "_x000D_" untuk carriage return.
    t = re.sub(r'_x[0-9A-Fa-f]{4}_', ' ', t)
    return t


def strip_boilerplate(text: str) -> str:
    """Buang potongan navigasi/footer yang berulang di semua halaman."""
    t = str(text)
    for pat in _BOILERPLATE_RE:
        t = pat.sub(' ', t)
    return t


def dedupe_title_prefix(text: str) -> str:
    """Situs menulis "Judul - UINSA Judul - UINSA <isi>"; sisakan satu salinan.

    Judul juga dihapus dari awal isi karena akan disimpan di field title.
    """
    t = str(text)
    m = _TITLE_RE.match(t)
    if not m:
        return t
    title = m.group('title').strip()
    rest = t[m.end():]
    # Buang salinan judul yang masih menggantung di awal isi supaya teks chunk
    # tidak diulang-ulang ("Gizi Program Studi Gizi Gizi ...").
    for _ in range(2):
        low = rest.lstrip()
        if low[:len(title)].lower() == title.lower():
            rest = low[len(title):]
    return rest


def extract_title(text: str, url: str = '') -> str:
    """Ambil judul halaman; cadangan: slug URL terakhir."""
    m = _TITLE_RE.match(str(text))
    if m:
        judul = m.group('title').strip(' -–|')
        if 5 <= len(judul) <= 200:
            return judul
    if url:
        slug = str(url).rstrip('/').split('/')[-1]
        slug = re.sub(r'[-_]+', ' ', slug).strip()
        if slug:
            return slug[:200]
    return 'Dokumen UINSA'


def clean_text(text: str, url: str = '') -> str:
    """Pembersihan utama: unicode, boilerplate, judul ganda, spasi."""
    t = fix_unicode(text)
    t = strip_boilerplate(t)
    t = dedupe_title_prefix(t)
    t = _WS_RE.sub(' ', t).strip()
    return t


def normalize_ws(text: str) -> str:
    """Rapatkan spasi dan baris baru."""
    return ' '.join(str(text).split())


def tokenize(text: str) -> list:
    """Tokenisasi leksikal untuk BM25.

    Angka dan kode penting (mis. "4.0", "2026", "S1") tetap disimpan karena
    pertanyaan mahasiswa sering memuat kode prodi, tahun, dan nominal.
    """
    t = unicodedata.normalize('NFKC', str(text)).lower()
    t = t.replace('-', ' ').replace('/', ' ').replace('.', ' ').replace(',', ' ')
    return _TOKEN_RE.findall(t)


def normalize_for_bm25(text: str) -> str:
    """Versi string dari tokenisasi BM25 (dipakai bila perlu string, bukan list)."""
    return ' '.join(tokenize(text))


def split_sentences(text: str) -> list:
    """Pecah teks menjadi kalimat untuk chunking sadar-kalimat."""
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])', normalize_ws(text))
    return [p.strip() for p in parts if p.strip()]
