"""Fallback UINSAGPT v3: jawaban tanpa training ulang.

Tiga lapis, dipanggil berurutan oleh `src/pipeline.py`:

  Lapis A - KB direct match. Pertanyaan dicocokkan dengan kolom
      `pertanyaan` knowledge base. Kalau mirip, jawaban kurasi dipakai
      langsung tanpa memanggil model, sehingga tidak pernah meleset karena
      retrieval-butuh-topik yang tidak masuk top-k.
  Lapis B - Fakta inti. Blok fakta resmi UINSA selalu disisipkan di depan
      konteks retrieval, jadi model punya jangkar untuk pertanyaan profil
      (rektor, akreditasi, fakultas, berdiri, twin towers).
  Lapis C - Saran pertanyaan. Kalau jawaban tetap ditolak, tawarkan
      pertanyaan knowledge base yang paling mirip sebagai arah.

Pencocokan memakai token kanonik: beberapa sebutan yang merujuk entitas
yang sama dipetakan ke satu token ("UINSA", "UIN Sunan Ampel", "UINSA
Surabaya" -> `uinsa`), supaya pertanyaan user dan pertanyaan knowledge
base bertemu meski berbeda rumusan kata.
"""

import re
from pathlib import Path

from . import config as C

# --------------------------------------------------------------- tokenisasi --
_TOKEN_RE = re.compile(r'[a-z0-9]+')

# Kata tanya dan penanda umum: tidak membedakan dua pertanyaan, jadi
# dibuang agar skor hanya dipengaruhi isi.
_STOP = {
    'apa', 'apakah', 'apaan', 'apaitu', 'apa saja', 'apa aja', 'siapa',
    'siapakah', 'siapa saja', 'siapa aja', 'kapan', 'kapankah', 'dimana',
    'di mana', 'dimanakah', 'mana', 'yang', 'dan', 'atau', 'itu', 'ini',
    'ada', 'adalah', 'dalam', 'pada', 'untuk', 'dengan', 'dari', 'ke',
    'sebagai', 'oleh', 'akan', 'tidak', 'juga', 'serta', 'bagi', 'agar',
    'supaya', 'karena', 'sehingga', 'namun', 'tetapi', 'tapi', 'melalui',
    'tentang', 'demi', 'sudah', 'telah', 'dapat', 'bisa', 'boleh', 'bolehkah',
    'tolong', 'mohon', 'silakan', 'minta', 'harus', 'lebih', 'paling',
    'sangat', 'banget', 'dong', 'sih', 'ya', 'iya', 'yaitu', 'gimana',
    'bagaimana', 'kenapa', 'mengapa', 'banyak', 'semua', 'antara', 'tahun',
    'hari', 'bulan', 'tanggal', 'sekarang', 'saat', 'terbaru', 'maksud',
    'contoh', 'misal', 'spt', 'yg', 'tsb', 'sbb', 'dsb', 'no', 'nomor',
    'saja', 'aja', 'sih', 'dong', 'ya', 'kok', 'lah', 'pun', 'deh',
    'saya', 'kami', 'kita', 'anda', 'kalian', 'mereka', 'nya',
}

# Satu entitas = satu token kanonik. Nilai pertama adalah token kanonik,
# sisanya semua sebutan yang dipetakan ke sana.
_ALIAS_GROUPS = [
    ('uinsa', ['uinsa', 'uins', 'uinsa surabaya', 'uin sunan ampel',
               'uin sunan ampel surabaya', 'uinsabk', 'uin', 'ia in sunan ampel']),
    ('sunan_ampel', ['sunan ampel', 'sunan', 'ampel', 'wali songo']),
    ('didirikan', ['didirikan', 'diresmikan', 'pendirian', 'dirintis',
                   'berawal']),
    ('rektor', ['rektor']),
    ('nama', ['nama', 'namanya', 'penamaan', 'namanya']),
    ('tokoh', ['tokoh', 'figure']),
    ('inspirasi', ['inspirasi', 'inspiration', 'terinspirasi', 'mengilhami']),
    ('akreditasi', ['akreditasi', 'akredetasi', 'predikat', 'peringkat']),
    ('kelebihan', ['kelebihan', 'keunggulan', 'lebih unggul', 'unggulan',
                    'lebih baik', 'keunggulan']),
    ('fakultas', ['fakultas']),
    ('prodi', ['prodi', 'program studi', 'jurusan', 'program', 'studi']),
    ('lokasi', ['lokasi', 'alamat', 'terletak', 'berada']),
    ('towers', ['twin', 'tower', 'towers', 'twin tower', 'twin towers',
                'menara kembar', 'integrated twin tower',
                'integrated twin towers']),
    ('kampus', ['kampus']),
    ('mahasiswa', ['mahasiswa', 'mhs']),
]

_ALIAS_INDEX = {}
for _canon, _forms in _ALIAS_GROUPS:
    for _f in _forms:
        _ALIAS_INDEX.setdefault(_f, _canon)

# Token yang menandai "subjek" pertanyaan; subjek yang sama di awal
# pertanyaan knowledge base adalah petunjuk kuat bahwa entry itu yang benar.
_SUBJECT_TOKENS = {'uinsa', 'rektor', 'fakultas', 'prodi', 'akreditasi',
                   'kelebihan', 'towers', 'kampus', 'didirikan'}

# Token topik: kalau pertanyaan menanyakan topik yang sama sekali tidak
# disebut entry KB, entry itu bukan jawabannya, meski kalimatnya mirip
# ("Fasilitas ... Fakultas Dakwah" vs "Prodi ... Fakultas Dakwah").
# Kata umum seperti "fakultas" dan "uinsa" sengaja tidak termasuk.
_TOPIC_TOKENS = {
    'fasilitas', 'visi', 'misi', 'dekan', 'rektor', 'prodi', 'ukt',
    'beasiswa', 'akreditasi', 'syarat', 'jadwal', 'biaya', 'pembayaran',
    'semester', 'nilai', 'skripsi', 'wisuda', 'kkn', 'magister', 'sarjana',
    'doktor', 'perpustakaan', 'perpus', 'ukm', 'penelitian', 'pengabdian',
    'lokasi',
    'pendirian', 'sejarah', 'logo', 'slogan', 'tagline', 'kurikulum',
    'dosen', 'pmb', 'jalur', 'pendaftaran', 'gelar', 'struktur', 'organisasi',
    'profil', 'towers', 'didirikan', 'tokoh', 'sistem', 'aplikasi',
    'menu', 'kontak', 'alamat', 'wifi', 'parkir', 'asrama', 'klinik',
    'perpustakaan', 'laboratorium',
}

# Kata penyempit: kalau ada di pertanyaan knowledge base tapi tidak di
# pertanyaan user, entry itu menjawab pertanyaan yang lebih sempit.
_QUALIFIER_TOKENS = {'wakil', 'pengganti'}

# Aturan tambahan: kalau pertanyaan menyebut potongan dan jawaban KB punya
# Minimal satu penanda yang cocok, skornya dinaikkan. Ini menutup kasus
# paraphrase yang tidak tertangkap cosine lexical.
_INTENT_RULES = [
    # "tokoh yang menjadi inspirasi nama UINSA" -> entri yang menyebut
    # Sunan Ampel sebagai asal nama.
    {'q_all': {'tokoh'}, 'q_any': {'inspirasi', 'nama'},
     'e_any': {'sunan_ampel'}, 'bonus': 0.12},
    {'q_all': {'didirikan'}, 'e_any': {'uinsa'}, 'bonus': 0.03},
    {'q_all': {'akreditasi'}, 'e_any': {'akreditasi'}, 'bonus': 0.10},
    {'q_all': {'kelebihan'}, 'e_any': {'kelebihan'}, 'bonus': 0.10},
    {'q_all': {'towers'}, 'e_any': {'towers'}, 'bonus': 0.10},
    # "apa saja prodi di Fakultas Sains dan Teknologi" -> daftar prodi FST.
    {'q_all': {'sains', 'teknologi'}, 'e_any': {'prodi'}, 'bonus': 0.15},
]


def tokenize(text: str) -> list:
    """Token konten: huruf kecil, tanpa kata tanya, tanpa tanda baca.

    Angka tetap disimpan meski satu digit, karena penanda campus ("Kampus 1",
    "Kampus 2") pembeda dua pertanyaan yang mirip. Angka Romawi ("I", "II")
    juga, karena membedakan dua pertanyaan yang nyaris sama.
    """
    words = _TOKEN_RE.findall(str(text).lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        if len(w) < 2 and not w.isdigit():
            continue
        out.append(_ALIAS_INDEX.get(w, w))
    return out


def raw_tokens(text: str) -> set:
    """Token konten tanpa pemetaan alias, dipakai sebagai pemutus seri."""
    return {w for w in _TOKEN_RE.findall(str(text).lower())
            if w not in _STOP and (len(w) > 1 or w.isdigit())}


def canonical_tokens(text: str) -> set:
    return set(tokenize(text))


class Match:
    """Hasil pencocokan pertanyaan user dengan entri knowledge base."""

    __slots__ = ('score', 'coverage', 'precision', 'entry', 'raw_overlap', 'extra')

    def __init__(self, score, coverage, precision, entry):
        self.score = score
        self.coverage = coverage
        self.precision = precision
        self.entry = entry
        self.raw_overlap = 0
        self.extra = 0

    @property
    def question(self):
        return self.entry.get('pertanyaan', '')

    @property
    def answer(self):
        return self.entry.get('jawaban', '')

    @property
    def source(self):
        return self.entry.get('sumber', '')

    def __repr__(self):
        return '<Match %.3f %s>' % (self.score, self.question[:50])


class FallbackEngine:
    """Mesin fallback: KB direct match, fakta inti, dan saran pertanyaan."""

    def __init__(self, kb_path=None, core_facts_path=None):
        self.kb_path = Path(kb_path or C.KB_CSV)
        self.core_facts_path = Path(core_facts_path or C.CORE_FACTS)
        self.entries = []
        self._core_chunk = None
        self._load_kb()

    # ------------------------------------------------------------------ muat
    def _load_kb(self):
        if not self.kb_path.exists():
            return
        try:
            import pandas as pd
        except ImportError:
            return
        try:
            df = pd.read_csv(self.kb_path, encoding='utf-8-sig')
        except Exception:
            return
        for row in df.to_dict('records'):
            pertanyaan = str(row.get('pertanyaan') or '').strip()
            jawaban = str(row.get('jawaban') or '').strip()
            if not pertanyaan or not jawaban:
                continue
            toks = tokenize(pertanyaan)
            entry = {
                'id': str(row.get('id') or ''),
                'kategori': str(row.get('kategori') or ''),
                'pertanyaan': pertanyaan,
                'jawaban': jawaban,
                'sumber': str(row.get('sumber') or ''),
                '_tokens': set(toks),
                '_head': toks[:4],
                '_raw': raw_tokens(pertanyaan),
            }
            self.entries.append(entry)

    # -------------------------------------------------------------- pencocok
    def _score(self, q_tokens, entry):
        e_tokens = entry['_tokens']
        if not q_tokens or not e_tokens:
            return 0.0, 0.0, 0.0
        inter = q_tokens & e_tokens
        coverage = len(inter) / len(q_tokens)
        precision = len(inter) / len(e_tokens)
        score = 0.6 * coverage + 0.4 * precision

        # Subjek pertanyaan yang sama-sama ada di awal pertanyaan knowledge
        # base: "UINSA" di depan pada "Kapan UIN Sunan Ampel ... didirikan?"
        subjek = q_tokens & _SUBJECT_TOKENS
        if subjek and subjek <= set(entry['_head']):
            score += 0.05

        for rule in _INTENT_RULES:
            if not rule['q_all'] <= q_tokens:
                continue
            if rule.get('q_any') and not (rule['q_any'] & q_tokens):
                continue
            if rule.get('e_any') and not (rule['e_any'] & e_tokens):
                continue
            score += rule['bonus']
            break

        # Beda topik: pertanyaan menanyakan "fasilitas", entry ini bicara
        # "prodi" - kalimatnya mirip, jawabannya tidak berlaku. Setiap topik
        # yang hilang menurunkan skor.
        q_topics = q_tokens & _TOPIC_TOKENS
        if q_topics:
            hilang = q_topics - e_tokens
            if hilang:
                score -= min(0.30, 0.15 * len(hilang))
        # "wakil rektor" bukan "rektor": kata penyempit yang tidak disebut
        # pertanyaan berarti entry itu menjawab pertanyaan lain.
        if e_tokens & _QUALIFIER_TOKENS and not (q_tokens & _QUALIFIER_TOKENS):
            score -= 0.15
        return score, coverage, precision

    def match(self, question: str, topn: int = 3) -> list:
        """Kembalikan `topn` entri KB yang paling mirip pertanyaannya."""
        q_tokens = canonical_tokens(question)
        if not q_tokens:
            return []
        q_raw = raw_tokens(question)
        scored = []
        for entry in self.entries:
            score, coverage, precision = self._score(q_tokens, entry)
            if score > 0:
                m = Match(score, coverage, precision, entry)
                # Kata yang sama persis (tanpa alias) dipakai sebagai pemutus
                # seri: "alamat" dan "lokasi" dianggap sama oleh alias, tapi
                # entri yang memakai kata asli pertanyaan lebih tepat.
                m.raw_overlap = len(q_raw & entry['_raw'])
                # Token yang ada di pertanyaan KB tapi tidak di pertanyaan
                # user: "Kampus 1" lebih sempit dari "lokasi kampus".
                m.extra = len(entry['_tokens'] - q_tokens)
                scored.append(m)
        scored.sort(key=lambda m: (m.score, m.raw_overlap, -m.extra, m.precision),
                    reverse=True)
        return scored[:topn]

    def best(self, question: str, min_score: float = None, min_coverage: float = None):
        """Entri KB terbaik untuk pertanyaan, atau None bila di bawah ambang.

        Cakupan (coverage) ikut diperiksa: pertanyaan "Kapan UINSA didirikan"
        lexical-nya mirip dengan "Sistem Informasi UINSA berdiri sejak kapan",
        sehingga jawaban itu tidak boleh dipakai hanya karena skornya tinggi.
        """
        min_score = C.KB_MATCH_MIN if min_score is None else min_score
        min_coverage = C.KB_MIN_COVERAGE if min_coverage is None else min_coverage
        # Kandidat diperiksa berurutan: yang pertama memenuhi skor dan
        # cakupan dipakai. Kandidat teratas bisa gagal cakupan ("Siapa
        # rektor UINSA" vs "Siapa nama Rektor UINSA"), sedangkan kandidat
        # kedua justru lebih lengkap.
        for m in self.match(question, topn=5):
            if m.score >= min_score and m.coverage >= min_coverage:
                return m
        return None

    def suggestions(self, question: str, n: int = 3) -> list:
        """Pertanyaan knowledge base terdekat, untuk dipakai saat penolakan."""
        return [m.question for m in self.match(question, topn=n)]

    # ------------------------------------------------------------- fakta inti
    def core_facts(self) -> str:
        """Isi blok fakta inti (dipin ke depan konteks retrieval)."""
        if self._core_chunk is not None:
            return self._core_chunk['text']
        teks = ''
        if self.core_facts_path.exists():
            try:
                teks = self.core_facts_path.read_text(encoding='utf-8').strip()
            except Exception:
                teks = ''
        if not teks:
            teks = ('UINSA adalah Universitas Islam Negeri Sunan Ampel Surabaya, '
                    'didirikan 1965 dan dilantik pada 5 Juli 1965.')
        self._core_chunk = {
            'chunk_id': 'core_facts',
            'doc_id': 'core_facts',
            'title': 'Fakta inti UINSA',
            'url': 'https://uinsa.ac.id/profil',
            'category': 'Profil dan sejarah',
            'text': teks,
            'max_chars': C.CORE_FACTS_MAX_CHARS,
        }
        return teks

    def core_chunk(self):
        """Pseudo-chunk fakta inti, disisipkan sebagai konteks pertama."""
        self.core_facts()
        return self._core_chunk
