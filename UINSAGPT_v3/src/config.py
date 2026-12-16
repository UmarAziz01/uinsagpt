"""Konfigurasi global UINSAGPT v3 (Hybrid RAG + QLoRA Qwen2.5-3B).

Semua path relatif terhadap root proyek (folder UINSAGPT_v3), sehingga kode
berjalan sama di Colab maupun mesin lokal tanpa perlu ubah konstanta.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / 'data'
RAW = DATA / 'raw'
PROCESSED = DATA / 'processed'
VECTORDB = DATA / 'vectordb'
DATASET_SFT = DATA / 'dataset_sft'
UAS_SIM = DATA / 'uas_sim'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'

RAW_CSV = RAW / 'uinsa_scraped_raw.csv'
CHUNKS_JSONL = PROCESSED / 'uinsa_chunks.jsonl'
BM25_INDEX = PROCESSED / 'bm25_index.pkl'
DENSE_EMB = VECTORDB / 'dense_embeddings.npy'
DENSE_META = VECTORDB / 'dense_meta.json'

# Dataset SFT gaya ChatML (Qwen2.5): messages = [system, user, assistant].
SFT_TRAIN = DATASET_SFT / 'train_qa.jsonl'
SFT_EVAL = DATASET_SFT / 'eval_qa.jsonl'
SFT_ALL = DATASET_SFT / 'all_qa.jsonl'

# QA kurasi (warisan v2, sudah diverifikasi LLM) dipakai sebagai sumber
# pasangan tanya-jawab untuk SFT v3.
QA_CURATED = PROCESSED / 'qa_curated.jsonl'
QA_ALL = PROCESSED / 'qa_all.jsonl'
UAS_SIM_CSV = UAS_SIM / 'uas_simulasi.csv'
KB_CSV = PROCESSED / 'knowledge_base.csv'
CORE_FACTS = PROCESSED / 'core_facts.txt'

LORA_DIR = MODELS / 'qwen25-3b-uinsa-lora'
BASE_MODEL = 'Qwen/Qwen2.5-3B-Instruct'

# ---------------------------------------------------------------- model ----
EMB_MODEL = 'intfloat/multilingual-e5-small'
# Bobot device 'cuda' dipakai bila tersedia; variabel lingkungan
# UINSAGPT_DEVICE='cpu' memaksa CPU (dipakai saat pengujian tanpa GPU).
DEVICE_ENV = 'UINSAGPT_DEVICE'
DEVICE = os.environ.get(DEVICE_ENV, '').strip() or None

# ----------------------------------------------------------- retrieval ----
TOP_K_RETRIEVE = 5      # kandidat chunk dari hybrid retriever
TOP_K_CONTEXT = 3       # chunk yang masuk ke prompt (sesuai blueprint)
RRF_K = 60              # konstanta Reciprocal Rank Fusion
BM25_TITLE_BOOST = 1    # judul ikut diindeks sekali (hasil sweep pada 383 pertanyaan)
MAX_CTX_CHARS = 1400    # batas karakter per chunk di prompt
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 320
NUM_BEAMS = 4            # beam search; 1 (greedy) jauh lebih hemat VRAM/RAM
DTYPE_ENV = 'UINSAGPT_DTYPE'   # paksa bf16/fp16/fp32 (mis. bf16 di CPU Xeon)
CHUNK_MIN_CHARS = 500   # blueprint: chunk 500-700 karakter
CHUNK_MAX_CHARS = 700
CHUNK_OVERLAP_CHARS = 100

# --------------------------------------------------------------- prompt ----
SYSTEM_PROMPT = (
    'Anda adalah UINSAGPT, asisten informasi akademik resmi UIN Sunan Ampel '
    'Surabaya (UINSA). Jawab pertanyaan pengguna secara akurat, sopan, dan '
    'terstruktur HANYA berdasarkan Konteks Dokumen yang diberikan. Jangan '
    'mengarang fakta di luar konteks. Jika informasi tidak tersedia dalam '
    'konteks, jawab dengan penolakan baku di bawah ini. Sertakan tautan '
    'sumber yang relevan di akhir jawaban bila tersedia di konteks.'
)
REFUSAL_ANSWER = (
    'Maaf, informasi tersebut tidak ditemukan dalam dokumen resmi UINSA yang '
    'tersedia. Silakan tanyakan seputar akademik, program studi, penerimaan '
    'mahasiswa baru, UKT, beasiswa, atau layanan kampus UINSA.'
)
REFUSAL_MARKER = 'tidak ditemukan dalam dokumen resmi UINSA'

# --------------------------------------------------------------- fallback ----
# Fallback membuat sistem tetap menjawab tanpa training ulang: jawaban
# diambil langsung dari knowledge base (Lapis A), fakta inti selalu
# disisipkan ke konteks (Lapis B), dan penolakan diberi saran pertanyaan
# (Lapis C).
USE_FALLBACK = True
KB_MATCH_MIN = 0.70       # skor minimum agar jawaban KB dipakai langsung
KB_MATCH_STRONG = 0.78    # di atas ini, retrieval diabaikan sepenuhnya
KB_MIN_COVERAGE = 0.75    # fraksi isi pertanyaan yang harus cocok, agar
                          # jawaban takmirip tidak dipakai
CORE_FACTS_MAX_CHARS = 1800   # batas karakter blok fakta inti di prompt
REFUSAL_SUGGESTIONS = True    # tawarkan pertanyaan terdekat saat menolak

# --------------------------------------------------------------- SFT ------
REFUSAL_RATIO = 0.12     # blueprint: 10-15% sampel negatif
GROUNDING_MIN = 0.6      # minimal fraksi kunci_fakta yang harus ada di konteks

# ------------------------------------------------------------- scraping ----
# Situs UINSA memblokir User-Agent non-browser (403), sehingga UA ini meniru
# browser dengan identitas crawler yang jelas. Tidak dipakai untuk v3 (data
# sudah ada), tapi tetap disimpan agar pipeline dapat disegarkan bila perlu.
HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 UINSA-GPT-Bot/3.0'),
    'Accept-Language': 'id-ID,id;q=0.9',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
}
SEED_URLS = [
    'https://uinsa.ac.id/',
    'https://pmb.uinsa.ac.id/',
    'https://ppid.uinsa.ac.id/',
]
ALLOWED_HOST_SUFFIXES = ('uinsa.ac.id',)
MAX_PAGES = 800
CRAWL_DELAY = 1.0
CONCURRENCY = 8

# 16 kategori wajib (bagian 5.2 dokumen rencana).
CATEGORIES = [
    'Profil dan sejarah',
    'Pimpinan dan organisasi',
    'Lokasi dan kampus',
    'Fakultas',
    'Program studi',
    'Pascasarjana',
    'Penerimaan mahasiswa baru',
    'UKT dan biaya',
    'Beasiswa',
    'Layanan akademik',
    'Skripsi dan kelulusan',
    'Fasilitas',
    'Kemahasiswaan',
    'Penelitian dan pengabdian',
    'Kerja sama dan alumni',
    'Kontak dan media resmi',
]

CATEGORY_KEYWORDS = {
    'Profil dan sejarah': ['sejarah', 'visi', 'misi', 'tujuan', 'didirikan',
                            'akreditasi institusi', 'profil'],
    'Pimpinan dan organisasi': ['rektor', 'dekan', 'ketua', 'wakil rektor',
                                'struktur organisasi', 'badan'],
    'Lokasi dan kampus': ['alamat', 'kampus', 'lokasi', 'surabaya', 'sidoarjo',
                          'bojonegoro', 'malang', 'jam layanan'],
    'Fakultas': ['fakultas ekonomi', 'fakultas tarbiyah', 'fakultas sains',
                 'fakultasdaqwah', 'fakultas adab'],
    'Program studi': ['program studi', 'prodi', 'jenjang', 'gelar',
                      'akreditasi prodi', 'kelas', 's1', 's2'],
    'Pascasarjana': ['pascasarjana', 'magister', 'doktor', 's3', 'm2', 'm3'],
    'Penerimaan mahasiswa baru': ['pmb', 'pendaftaran', 'jalur masuk',
                                  'jadwal pmb', 'syarat masuk', 'daya tampung',
                                  'daftar ulang', 'ujian mandiri'],
    'UKT dan biaya': ['ukt', 'biaya kuliah', 'biaya pendidikan', 'spp',
                       'pembayaran', 'golongan', 'tarif'],
    'Beasiswa': ['beasiswa', 'kip-kuliah', 'kip k', 'tahfidz', 'kategori prestasi'],
    'Layanan akademik': ['siakad', 'krs', 'khs', 'cuti', 'kalender akademik',
                          'elearning', 'e-learning', 'simak', 'kampusvirtual',
                          'kampus virtual'],
    'Skripsi dan kelulusan': ['skripsi', 'yudisium', 'wisuda', 'legalisir',
                               'ijazah', 'kelulusan', 'sidang'],
    'Fasilitas': ['perpustakaan', 'mahad', 'ma’had', 'asrama', 'laboratorium',
                  'gedung', 'sarana', 'poliklinik', 'klinik', 'ruang kelas'],
    'Kemahasiswaan': ['ukm', 'ormawa', 'bem', 'konseling', 'mahasiswa',
                      'himpunan', 'ketua'],
    'Penelitian dan pengabdian': ['lppm', 'kkn', 'ppl', 'pengabdian',
                                   'penelitian', 'jurnal', 'publikasi'],
    'Kerja sama dan alumni': ['kerjasama', 'kerja sama', 'alumni', 'tracer',
                               'karier', 'magna cum laude'],
    'Kontak dan media resmi': ['kontak', 'telepon', 'email', 'instagram',
                                'youtube', 'whatsapp', 'media sosial'],
}


def ensure_directories() -> None:
    """Buat seluruh folder output yang dibutuhkan pipeline."""
    for d in (RAW, PROCESSED, VECTORDB, DATASET_SFT, UAS_SIM, MODELS, RESULTS):
        d.mkdir(parents=True, exist_ok=True)


def device() -> str:
    """Device yang dipakai model: env UINSAGPT_DEVICE > cuda bila ada > cpu."""
    if DEVICE:
        return DEVICE
    try:
        import torch

        if torch.cuda.is_available():
            return 'cuda'
    except Exception:
        pass
    return 'cpu'
