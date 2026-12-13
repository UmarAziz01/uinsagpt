# UINSAGPT v3 - Hybrid RAG + QLoRA Qwen2.5-3B-Instruct

Implementasi Taskship UINSAGPT (Tugas Akhir *Text Analytics*) memakai arsitektur
v3: **retriever hybrid (BM25 + dense E5, digabung Reciprocal Rank Fusion)**
sebagai jangkar fakta, lalu **Qwen2.5-3B-Instruct yang di-fine-tune dengan QLoRA**
sebagai generator jawaban yang patuh pada konteks.

Blueprint lengkap ada di [`readme.md`](readme.md).

---

## 1. Apa yang berubah dari v2

| Aspek | v2 (T5) | v3 (Qwen2.5) |
|---|---|---|
| Retriever | TF-IDF + MiniLM, skor dijumlahkan | **BM25 + multilingual-E5-small**, digabung **RRF (k=60)** |
| Chunking | 80-120 kata | **500-700 karakter, overlap 100** (blueprint) |
| Corpus | 48.874 chunk (v2) | **43.043 chunk** dari 3.730 dokumen (dibersihkan ulang) |
| Generator | IndoNanoT5-base (seq2seq) | **Qwen2.5-3B-Instruct + adapter LoRA** (ChatML) |
| Prompt | teks biasa | **ChatML** (`system`, `user`, `assistant`) + sumber URL |
| SFT | teks masuk/keluar | **messages** gaya percakapan |
|apps | 2 tab | 3 tab + **panel transparansi RAG** (skor BM25/dense/RRF) |

Data corpus **tidak di-crawl ulang**: dokumen hasil scraping sebelumnya
(3.731 halaman, 42.670 chunk) dipakai ulang dan dibersihkan ulang.

---

## 2. Arsitektur

```text
Pertanyaan pengguna
        |
        v
+-------------------------------+
|  Hybrid Retriever             |
|  BM25 (leksikal) + E5 (dense) |
|  -> Reciprocal Rank Fusion    |
+-------------------------------+
        | Top-3 chunk + URL
        v
+-------------------------------+
|  Prompt Builder (ChatML)      |
|  system + konteks + pertanyaan|
+-------------------------------+
        |
        v
+-------------------------------+
|  Qwen2.5-3B + adapter LoRA    |
+-------------------------------+
        |
        v
Jawaban terstruktur + tautan sumber
```

---

## 3. Struktur direktori

```text
UINSAGPT_v3/
├── readme.md                     # blueprint arsitektur v3
├── README.md                     # panduan ini
├── requirements.txt
├── app/
│   └── app.py                    # UI Streamlit (chat, UAS batch, evaluasi)
├── src/
│   ├── config.py                 # path + parameter global
│   ├── text_cleaner.py           # normalisasi unicode, buang boilerplate
│   ├── chunker.py                # chunk 500-700 karakter, label kategori
│   ├── retriever.py              # BM25 + dense E5 + RRF
│   ├── prompt_template.py        # ChatML + deteksi penolakan
│   ├── generator.py              # Qwen2.5-3B + LoRA
│   └── pipeline.py               # orkestrasi tanya-jawab
├── scripts/
│   ├── build_chunks.py           # raw CSV -> chunk JSONL
│   ├── build_index.py            # indeks BM25 + embedding dense
│   ├── build_qa_sft.py           # QA terkurasi -> dataset SFT ChatML
│   ├── build_colab_package.py    # paket ZIP untuk Colab
│   ├── run_evaluation.py         # Hit@k, MRR, ROUGE-L, key fact
│   ├── run_uas.py                # 60 soal simulasi UAS
│   ├── regression_check.py       # uji regresi (kompilasi, impor, inti)
│   └── scan_chars.py             # pemindai karakter asing
├── notebooks/
│   ├── 00_self_attention_demo.ipynb       # demo Attention(Q,K,V) dari nol
│   ├── 01_data_prep_and_qa_generator.ipynb
│   ├── 02_finetune_qwen25_3b_qlora.ipynb
│   └── 03_rag_evaluation.ipynb
├── data/
│   ├── raw/uinsa_scraped_raw.csv # 3.731 dokumen hasil scraping
│   ├── processed/                 # chunks, indeks BM25, QA terkurasi
│   ├── dataset_sft/               # train_qa.jsonl, eval_qa.jsonl
│   ├── vectordb/                  # embedding dense (dibuat ulang)
│   └── uas_sim/uas_simulasi.csv  # 60 soal manual
├── models/qwen25-3b-uinsa-lora/  # adapter LoRA hasil training Colab
└── results/                       # laporan evaluasi
```

---

## 4. Alur kerja

### 4.1 Di Colab (disarankan)

Training dan embedding butuh GPU; mesin lokal tidak punya GPU yang cukup.

1. Siapkan paket:

   ```bash
   python scripts/build_colab_package.py
   ```

   Hasilnya `UINSAGPT_v3_colab.zip` di folder induk.

2. Unggah ZIP (atau folder `UINSAGPT_v3/`) ke Google Drive, lalu buka
   `notebooks/01_data_prep_and_qa_generator.ipynb` di Colab (runtime **GPU T4**).
   Notebook memasang dependensi, memuat proyek dari Drive, membangun chunk,
   indeks BM25 + dense, dan dataset SFT.

3. Jalankan `notebooks/02_finetune_qwen25_3b_qlora.ipynb` (T4 16 GB cukup).
   Adapter LoRA disimpan ke Drive sebagai
   `MyDrive/UINSAGPT_v3/models/qwen25-3b-uinsa-lora`.

4. Jalankan `notebooks/03_rag_evaluation.ipynb` untuk metrik retrieval,
   metrik generation, dan simulasi UAS. Hasilnya disalin ke
   `MyDrive/UINSAGPT_v3/results`.

### 4.2 Di mesin lokal (CPU)

```bash
pip install -r requirements.txt

python scripts/build_chunks.py       # data/raw -> data/processed/uinsa_chunks.jsonl
python scripts/build_index.py        # indeks BM25 + embedding dense (CPU cukup, sekitar 10 menit)
python scripts/build_qa_sft.py       # dataset SFT ChatML
python scripts/regression_check.py   # uji regresi, harus "SEMUA LULUS"
python scripts/run_evaluation.py     # metrik retrieval saja (tanpa model)
streamlit run app/app.py             # antarmuka
```

Embedding dense 42.670 chunk di CPU memerlukan waktu (±10 menit) dan RAM
sekitar 3 GB. Setting `UINSAGPT_DEVICE=cpu` memaksa pemakaian CPU:

```bash
UINSAGPT_DEVICE=cpu python scripts/run_evaluation.py
```

Di sidebar Streamlit ada pilihan device `cpu`/`cuda`, model dasar, dan lokasi
adapter LoRA. Panel **"Lihat Konteks & Skor Retrieval"** menampilkan skor
BM25, skor dense, skor RRF, peringkat, dan URL sumber tiap potongan - ini
yang dipakai saat presentasi ke dosen penguji.

---

## 5. Konfigurasi penting (`src/config.py`)

| Parameter | Nilai | Arti |
|---|---|---|
| `TOP_K_RETRIEVE` | 5 | kandidat chunk dari retriever |
| `TOP_K_CONTEXT` | 3 | chunk yang masuk ke prompt |
| `RRF_K` | 60 | konstanta Reciprocal Rank Fusion |
| `CHUNK_MIN/MAX_CHARS` | 500 / 700 | ukuran chunk |
| `CHUNK_OVERLAP_CHARS` | 100 | tumpang tindih antar chunk |
| `REFUSAL_RATIO` | 0.12 | porsi sampel negatif pada dataset SFT |
| `GROUNDING_MIN` | 0.6 | minimal fraksi kunci fakta di konteks |
| `MAX_PROMPT_TOKENS` | 2048 | batas prompt (ChatML + konteks) |

---

## 6. Evaluasi

`scripts/run_evaluation.py` menghitung:

* **Retrieval** - Hit Rate@1/@3/@5 dan MRR untuk tiga metode (BM25, dense,
  hybrid RRF) terhadap dokumen sumber tiap pertanyaan.
* **Generation** - ROUGE-L, key-fact accuracy (fraksi kunci fakta yang muncul
  di jawaban), dan tingkat penolakan.

```bash
python scripts/run_evaluation.py --generation --device cuda
```

`scripts/run_uas.py` menjalankan 60 soal simulasi UAS manual dan menyimpan
`results/uas_simulasi_hasil.csv` beserta ringkasan JSON.

Laporan tersimpan di `results/evaluation_report.json`.

### Angka pengukuran (lokal, CPU, korpus 43.053 chunk)

Retrieval diukur terhadap dokumen sumber tiap pertanyaan.

**383 pertanyaan QA terkurasi (seluruh set):**

| Metode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 (leksikal) | 0.444 | 0.554 | 0.585 | 0.499 |
| Dense E5 (semantik) | 0.426 | 0.525 | 0.548 | 0.473 |
| **Hybrid RRF** | **0.457** | **0.593** | **0.624** | **0.525** |

**60 pertanyaan pertama (lebih mudah, untuk perbandingan cepat):**

| Metode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.683 | 0.767 | 0.783 | 0.729 |
| Dense E5 | 0.617 | 0.767 | 0.800 | 0.688 |
| **Hybrid RRF** | **0.700** | **0.900** | **0.900** | **0.786** |

Gabungan RRF menang di semua metrik pada kedua set - inilah argumen utama
bababel "Tahap 2" pada laporan.

Sweep parameter BM25 (383 pertanyaan): pengulangan judul saat indeks dibuat
0 kali -> hit@1 0,439 / MRR 0,491; 1 kali -> 0,444 / 0,499; 2 kali -> 0,444 /
0,500 (tapi lebih buruk pada 60 pertanyaan pertama). Dipakai 1 kali.

Baseline ekstraktif (cuplikan konteks, tanpa model) pada 60 soal UAS dengan
retriever hybrid: key-fact accuracy **0.550**, 33 soal benar sempurna,
tingkat penolakan 0. Angka generation final diambil dari notebook 03 di Colab,
karena di sana generasi berjalan di GPU.

Dataset SFT: 307 pasangan QA terkurasi -> 275 lolos uji grounding (jawabannya
benar-benar ada di korpus), 32 dibuang, ditambah 37 sampel negatif
(11,9% penolakan) -> **312 sampel**, split latih 265 / evaluasi 47.

---

## 7. Catatan dan batasan

* **Tidak ada crawling baru.** Semua dokumen berasal dari scraping sebelumnya
  (3.731 halaman, 16 kategori). Tanggal scrape tiap chunk tersimpan di field
  `scraped_at`.
* **Pembersihan bersifat konservatif.** Navigasi/footer yang berulang dibuang,
  judul ganda dirapikan; isi berita tetap dipertahankan agar tidak kehilangan
  informasi.
* **Dataset SFT** berasal dari QA terkurasi LLM pada proyek sebelumnya
  (307 pasangan terverifikasi + 76 arsip). Konteksnya diambil ulang dari
  retriever v3 supaya pola latih sama dengan pola pakai.
* **Adapter LoRA harus dilatih di Colab** - model 3B tidak muat di laptop
  tanpa GPU (VRAM lokal 2 GB). Tanpa adapter, aplikasi tetap jalan memakai
  model dasar, hanya gaya jawabannya belum UINSA.
* `scripts/scan_chars.py` dipakai sebagai pengaman: ia mencari karakter asing
  (CJK, Cyrillic, dan sejenisnya) yang pernah muncul diam-diam di kode.
