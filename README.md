# UINSAGPT v3 — Hybrid RAG + QLoRA Fine-Tuned Qwen2.5-3B-Instruct

Dokumentasi lengkap proyek **UINSAGPT** (Tugas Akhir mata kuliah *Text Analytics*):
dari pengumpulan data portal UINSA sampai sistem chat yang siap didemokan.

| | |
|---|---|
| **Nama sistem** | UINSAGPT v3 |
| **Arsitektur** | Hybrid Retrieval-Augmented Generation (BM25 + multilingual-E5 + RRF) → Qwen2.5-3B-Instruct + adapter LoRA (ChatML) |
| **Corpus** | 3.731 halaman portal UINSA → 43.053 chunk (500–700 karakter, overlap 100) |
| **Model** | `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4) + LoRA r=16, α=32, 3 epoch |
| **Dataset SFT** | 312 pasangan ChatML (275 positif ber-grounding + 37 negatif/penolakan) |
| **Mesin eval** | Google Colab Tesla T4 15,6 GB (fp16 — T4 tidak mendukung bf16) |
| **Mesin lokal** | CPU only (Quadro P400 2 GB tidak cukup untuk model 3B) |
| **Hasil utama** | Hybrid RRF: Hit@1 0,457 · Hit@3 0,593 · MRR 0,525 (memangsi BM25 dan Dense) |

---

## Daftar Isi

1. [Ringkasan & Klaim Utama](#1-ringkasan--klaim-utama)
2. [Arsitektur End-to-End](#2-arsitektur-end-to-end)
3. [Tahap 0 — Pengumpulan Data](#3-tahap-0--pengumpulan-data)
4. [Tahap 1 — Cleaning & Chunking](#4-tahap-1--cleaning--chunking)
5. [Tahap 2 — Indeks Hybrid Retrieval](#5-tahap-2--indeks-hybrid-retrieval)
6. [Tahap 3 — Dataset SFT](#6-tahap-3--dataset-sft)
7. [Tahap 4 — Fine-Tuning QLoRA](#7-tahap-4--fine-tuning-qlora)
8. [Tahap 5 — Evaluasi](#8-tahap-5--evaluasi)
9. [Tahap 6 — Deployment](#9-tahap-6--deployment)
10. [Struktur Folder](#10-struktur-folder)
11. [Cara Menjalankan](#11-cara-menjalankan)
12. [Catatan Teknik & Jebakan](#12-catatan-teknik--jebakan-yang-sudah-diperbaiki)
13. [Batasan & Tugas Lanjutan](#13-batasan--tugas-lanjutan)

---

## 1. Ringkasan & Klaim Utama

UINSAGPT adalah chatbot informasi akademik UIN Sunan Ampel Surabaya. Masalahnya:
model bahasa besar cenderung **halusinasi** (mengarang fakta), terutama untuk
informasi lokal seperti nama prodi, nominal UKT, dan jadwal PMB.

Solusi yang dipakai adalah **RAG sebagai jangkar fakta**: jawaban tidak
diambil dari memori model, melainkan dari potongan dokumen resmi UINSA yang
ditarik oleh retriever hybrid. Model generatifnya (Qwen2.5-3B) lalu dilatih
menerjemahkan potongan itu menjadi jawaban natural dan **menolak** pertanyaan
yang jawabannya tidak ada di dokumen.

Tiga klaim yang dijawab dokumen ini:

1. **Gabungan leksikal + semantik lebih baik daripada masing-masing.**
   BM25 (kata kunci, kode prodi, nominal) dan dense E5 (makna kalimat)
   saling menutupi kelemahan; digabung dengan Reciprocal Rank Fusion →
   Hit@1 naik dari 0,444 (BM25) dan 0,426 (dense) menjadi **0,457**, MRR dari
   0,499/0,473 menjadi **0,525**.
2. **Fine-tuning dengan data ber-grounding mengurangi penolakan berlebihan.**
   Versi sebelumnya (v2) memakai dataset dengan 41% baris penolakan sehingga
   model menolak 55% soal UAS. Di v3 porsinya ditahan di **11,9%** lewat uji
   *grounding* (jawabannya harus benar-benar ada di korpus).
3. **Sistem bisa diaudit.** Antarmuka menampilkan skor retrieval (BM25, dense,
   RRF) dan URL sumber tiap potongan, jadi dosen penguji bisa langsung
   memeriksa dasar faktual jawaban.

---

## 2. Arsitektur End-to-End

```text
            ┌──────────────────────────────────────────────┐
            │  TAHAP 0-1  Pengumpulan & Persiapan Data     │
            │  crawling portal uinsa.ac.id  →  3.731 dokumen │
            │  cleaning + chunking  →  43.053 chunk          │
            └───────────────────────┬──────────────────────┘
                                    │  data/processed/uinsa_chunks.jsonl
                                    ▼
            ┌──────────────────────────────────────────────┐
            │  TAHAP 2  Indeks Hybrid Retrieval             │
            │  ┌──────────────┐        ┌──────────────────┐ │
            │  │ BM25 (scipy) │        │ Dense E5 (384-d) │ │
            │  │  leksikal    │        │  semantik        │ │
            │  └──────┬───────┘        └────────┬─────────┘ │
            │         │  Reciprocal Rank Fusion  │           │
            │         │  RRF(d) = Σ 1/(60+rank)  │           │
            │         └────────────┬─────────────┘           │
            └──────────────────────┼────────────────────────┘
                                   │  Top-3 chunk + URL sumber
                                   ▼
            ┌──────────────────────────────────────────────┐
            │  TAHAP 3-4  Prompt ChatML + Fine-Tuning      │
            │  system + "Konteks Dokumen:" + pertanyaan      │
            │  → Qwen2.5-3B-Instruct + adapter LoRA          │
            └───────────────────────┬──────────────────────┘
                                    │  jawaban terstruktur + tautan sumber
                                    ▼
            ┌──────────────────────────────────────────────┐
            │  TAHAP 5-6  Evaluasi + Deployment             │
            │  Hit@k/MRR · ROUGE-L · key-fact accuracy      │
            │  Streamlit + panel transparansi RAG           │
            └──────────────────────────────────────────────┘
```

Prinsip yang dipegang di semua tahap: **tidak ada langkah yang mengarang
data.** Kalau sebuah pasangan tanya-jawab tidak bisa diverifikasi ada di korpus, ia dibuang
bukan dipaksakan masuk.

---

## 3. Tahap 0 — Pengumpulan Data

**Sumber:** portal resmi UINSA (`uinsa.ac.id` dan subdomainnya: `pmb.uinsa.ac.id`,
`ppid.uinsa.ac.id`, `repository.uinsa.ac.id`, `digilib.uinsa.ac.id`).

**Yang dilakukan pada versi ini:** tidak ada crawling baru. Dokumen hasil
crawling sebelumnya dipakai ulang (`data/raw/uinsa_scraped_raw.csv`, 3.731
halaman) karena waktu pengerjaan terbatas dan korpus yang ada sudah cukup
mencakup 16 kategori dokumen rencana. Setelah itu korpus diperluas dengan
daftar URL baru (`urllist.txt`, 328 tautan termasuk dokumen Google Drive)
sehingga jumlah dokumen menjadi **3.987** — dan ditambah knowledge base
sendiri (lihat di bawah) menjadi **5.558 dokumen / 47.887 chunk**.

Skripnya tetap ada (`src/scraper.py` + `scripts/crawl_async.py`) dan sudah
diuji live — berguna bila korpus ingin disegarkan:

```bash
python scripts/crawl_async.py --max-pages 800 --concurrency 8
```

### Menambah daftar URL baru (mis. `urllist.txt`)

Korpus bisa diperluas tanpa kehilangan data lama. `--seed-file` membaca
daftar URL (satu per baris) dan `--merge` menggabungkan hasilnya ke CSV
korpus yang ada — URL yang sama diperbarui, sisanya ditambahkan:

```bash
python scripts/crawl_async.py --seed-file urllist.txt --merge --max-pages 1200
```

Berkas PDF kini ikut dibaca teksnya (`pypdf`), karena daftar URL baru
banyak berisi dokumen PPID berbentuk PDF. Tautan Google Drive (dokumen PPID
yang dibagikan lewat Drive) diambil terpisah:

```bash
python scripts/fetch_drive_docs.py --seed-file urllist.txt --merge
```

Script ini mengunduh tiap berkas Drive dengan `gdown`, mengekstrak teksnya
(PDF/DOCX/teks biasa), lalu menggabungkannya ke korpus. Berkas privat akan
gagal diunduh dan dilewati.

Setelah korpus bertambah, ulangi Tahap 1–3 (chunking → indeks → dataset
SFT) supaya konteks dan pasangan tanya-jawab ikut mencakup isi baru.
Konteks tiap pasangan SFT diambil ulang dari retriever, jadi data baru
ikut memengaruhi training walau pasangan tanya-jawab-nya tetap sama.

### Knowledge base (1.579 pasang tanya-jawab)

`data/processed/knowledge_base.csv` berisi 1.571 pasangan tanya-jawab UINSA
(142 sumber: MyUINSA, UINSA, Pedoman Akademik, Digital Library, Perpustakaan,
dll.). Skrip `import_knowledge_base.py` mengubahnya menjadi dua keluaran:

```bash
python scripts/import_knowledge_base.py
```

| Keluaran | Isi |
|---|---|
| `data/processed/qa_kb.jsonl` | 1.579 pasang QA (skema `qa_curated.jsonl`) → sumber dataset SFT tambahan |
| `data/raw/kb_corpus.csv` | 1.571 dokumen (satu per pasang tanya-jawab, URL `kb://<id>`) → sumber korus tersendiri |

Knowledge base **bukan** hanya teks jawaban: setiap pasang menjadi dokumen
korpus dengan URL `kb://`, jadi retriever bisa mencarinya dan memakainya
sebagai konteks latih. Tidak ada jawaban yang "dibuat-buat" — konteks tetap
diambil dari korpus, sehingga aturan anti-halusinasi tetap berlaku.

Baris knowledge base yang jawabannya tidak bisa ditemukan di korpus (35 dari
1.571) dibuang oleh uji grounding, sama seperti pasangan QA terkurasi.

Untuk ikut serta dalam chunking, jalankan:

```bash
python scripts/build_chunks.py --extra-csv data/raw/kb_corpus.csv
```

**Catatan penting untuk crawling (jika nanti diulang):**

* Situs UINSA memblokir **403 Forbidden** untuk User-Agent non-browser.
  Percobaan pertama dengan `urllib` gagal total dan *tampak* melanggar
  robots.txt, padahal `robots.txt` sebenarnya berisi `Allow: /`. Penyebabnya:
  `urllib.robotparser` menandai `disallow_all = True` ketika file gagal dibaca.
  **Perbaikan:** ambil `robots.txt` lewat sesi HTTP sendiri dengan UA yang sama
  dengan request halaman, lalu `parser.parse(body.splitlines())`, dan perlakukan
  status 4xx/5xx sebagai "boleh" (RFC 9309).
* User-Agent harus menyerupai browser (Chrome/Safari); identitas crawler
  boleh ditambahkan di akhir string UA.
* Crawler berjalan asinkron (aiohttp, 8 konkurensi, jeda 1 detik antar
  request) agar server tidak kewalahan.

```python
HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 UINSA-GPT-Bot/3.0'),
    'Accept-Language': 'id-ID,id;q=0.9',
}
```

---

## 4. Tahap 1 — Cleaning & Chunking

Kode: `src/text_cleaner.py`, `src/chunker.py`, `scripts/build_chunks.py`.

### 4.1 Pembersihan

| Yang dibuang/dirapikan | Cara |
|---|---|
| Navigasi & footer berulang | Daftar pola (tema WordPress): *All rights reserved*, *Related Posts*, *Baca juga*, *KEMENTERIAN AGAMA*, *NIR No. …*, dan seterusnya |
| Navigasi tapi **bukan** isi | Pola-pola di atas dibuat *case-insensitive*; frasa "Kementerian Agama" (184 dokumen, isi sah) harus tetap utuh, jadi pola versi *exact-case* dipisah |
| Karakter rusak | NFKC + `_x000D_` (sisa konversi Word ke HTML) + smart quote/em-dash/NBSP |
| Judul ganda | Halaman ditulis "Judul - UINSA Judul - UINSA …"; satu salinan dibuang, sisanya disimpan di field `title` |
| Spasi ganda & baris kosong | Collapsing `\s+` |

### 4.2 Chunking

Mengikuti blueprint: **500–700 karakter, overlap 100 karakter**, pemotongan
sadar-kalimat (kalimat tidak dipotong di tengah).

```
chunk_id, doc_id, title, url, text, category, scraped_at
```

* **43.053 chunk** dari 3.731 dokumen (rata-rata 11 chunk per halaman).
* **Penting:** dokumen pendek (< 500 karakter, misalnya halaman mata kuliah)
  **tidak boleh dibuang** — versi pertama sempat hilang dari korpus dan
  pertanyaan tentang isinya jadi tidak bisa dijawab.
* Kategori tiap chunk dilabeli otomatis ke **16 kategori** dokumen rencana
  (profil, fakultas, prodi, PMB, UKT, beasiswa, layanan akademik, …) memakai
  kata kunci teks + petunjuk URL; chunk yang tidak dikenali mewarisi kategori
  dominan dokumennya.

---

## 5. Tahap 2 — Indeks Hybrid Retrieval

Kode: `src/retriever.py`.

### 5.1 BM25 (leksikal)

Formula BM25Okapi dihitung dengan **matriks sparse** (SciPy CSR), bukan
loop Python, supaya 43 ribu dokumen tetap cepat:

$$\text{score}(D,Q)=\sum_{t\in Q} \text{idf}(t)\cdot\frac{tf(t,D)(k_1+1)}{tf(t,D)+k_1(1-b+b\frac{|D|}{avgdl})}$$

dengan $k_1=1{,}5$, $b=0{,}75$, dan $\text{idf}(t)=\ln\!\left(1+\frac{N-df+0{,}5}{df+0{,}5}\right)$.

Judul dokumen ikut diindeks **sekali** (bukan diulang). Sweep pada 383
pertanyaan menunjukkan pengulangan judul justru *merusak* karena kata
"uinsa" muncul di semua halaman:

| Boost judul | Hit@1 | MRR |
|---|---|---|
| 0× | 0,439 | 0,491 |
| **1× (dipakai)** | **0,444** | **0,499** |
| 2× | 0,444 | 0,500 (tapi worse pada 60 soal pertama) |

### 5.2 Dense E5 (semantik)

Model: `intfloat/multilingual-e5-small` (33 juta parameter, 384 dimensi).
E5 demanding awalan berbeda untuk dokumen dan pertanyaan:

```python
embeddings = model.encode(['passage: ' + text_chunk])   # korpus
query_vec  = model.encode(['query: ' + pertanyaan])     # pertanyaan
```

Vektor dinormalisasi (L2) sehinggasimilarity cosinus = dot product.
Indeks disimpan sebagai `dense_embeddings.npy` (43.053×384 float32, 66 MB).

### 5.3 Reciprocal Rank Fusion

Skor leksikal dan semantik **tidak dijumlahkan** (satuan dan skalanya berbeda),
melainkan peringkatnya digabung:

$$\text{RRF}(d)=\sum_{r\in\{\text{BM25},\text{dense}\}}\frac{1}{k+\text{rank}_r(d)},\qquad k=60$$

`rank` dimulai dari 1. Chunk yang masuk top-k kedua metode mendapat skor
gabungan tertinggi.

---

## 6. Tahap 3 — Dataset SFT

Kode: `scripts/build_qa_sft.py`.

Pasangan tanya-jawab bersumber dari **QA terkurasi LLM** (307 pasangan yang
sudah diverifikasi faktualnya pada versi sebelumnya) dan **knowledge base**
(1.579 pasang, `data/processed/qa_kb.jsonl`). Yang di-*rebuild* adalah
**konteksnya**: konteks diambil ulang dari retriever hybrid yang sama dengan
saat inferensi, sehingga pola latih identik dengan pola pakai.

Hasil dataset pada versi ini: **1.806 pasangan positif + 246 negatif = 2.052
sampel** (1.744 latih / 308 evaluasi). Rincian per sumber:

| Sumber | Pasangan | Grounded | Dibuang |
|---|---|---|---|
| QA terkurasi | 307 | 270 | 37 |
| Knowledge base | 1.579 | 1.536 | 35 |

Baris knowledge base yang tidak punya `sumber_url` memakai pencarian anchor
langsung ke seluruh korpus (BM25 + pencocokan kunci fakta) saat grounding
gagal, karena konteksnya memang tidak mungkin ditemukan lewat URL asal.

### 6.1 Uji grounding (anti-halusinasi)

Sebelum masuk dataset, setiap pasangan diuji: apakah kunci faktanya benar-benar
muncul di konteks hasil retrieval?

```text
grounding = (jumlah kunci fakta yang ≥80% token-nya ada di konteks) / (jumlah kunci fakta)
```

* `grounding < 0,6` → konteks ditambah *chunk jangkar*: potongan dari dokumen
  sumber yang **paling memuat kunci fakta** (bukan chunk id lama, karena
  chunking v3 berbeda). 109 pasangan tertolong dengan cara ini.
* Kalau setelah penjangkaran masih `grounding < 0,6` → pasangan **dibuang**
  (72 pasang: 37 QA terkurasi + 35 knowledge base). Melatih model pada
  pasangan seperti itu berarti mengajarinya menjawab fakta yang tidak ada di
  dokumen.

### 6.2 Sampel negatif (latihan menolak)

Sekitar **12%** sampel memakai konteks milik pertanyaan lain, dengan jawaban
penolakan baku. Porsi ini dijaga ketat: versi sebelumnya sempat 41% baris
penolakan dan modelnya menolak 55% soal UAS.

### 6.3 Format ChatML

```json
{
  "messages": [
    {"role": "system", "content": "Anda adalah UINSAGPT, asisten informasi akademik resmi UIN Sunan Ampel Surabaya (UINSA). Jawab ... HANYA berdasarkan Konteks Dokumen ..."},
    {"role": "user", "content": "Konteks Dokumen:\n[1] (Sumber: https://uinsa.ac.id/...) Judul: ...\n\n[2] ...\n\nPertanyaan: ..."},
    {"role": "assistant", "content": "Berdasarkan dokumen resmi UINSA, ...\n\nSumber referensi: https://uinsa.ac.id/..."}
  ]
}
```

**Komposisi akhir:** 307 pasangan → 275 lolos grounding + 37 negatif = **312
sampel**, split latih **265** / evaluasi **47** (85/15).
Rata-rata grounding sampel positif: **0,973**.

---

## 7. Tahap 4 — Fine-Tuning QLoRA

Kode/notebook: `notebooks/02_finetune_qwen25_3b_qlora.ipynb`.

| Parameter | Nilai |
|---|---|
| Model dasar | `Qwen/Qwen2.5-3B-Instruct` |
| Kuantisasi | 4-bit NF4 + double quant (`bitsandbytes`) |
| LoRA r / α / dropout | 16 / 32 / 0,05 |
| Target modules | q,k,v,o,gate,up,down_proj |
| max_seq_length | 2048 |
| Batch / accum | 2 / 4 (efektif 8) |
| Learning rate | 2e-4, scheduler cosine |
| Epoch | maks 4, dihentikan lebih awal oleh early stopping |
| Compute dtype | **fp16** (lihat catatan di bawah) |

### Angka pada progress bar itu apa?

Angka di ujung progress bar itu **bukan jumlah epoch**, melainkan jumlah
*langkah training* (optimizer step):

```
1.744 sampel latih / batch 2          = 872 mikro-batch per epoch
872 mikro-batch / grad_accum 4         = 218 langkah optimizer per epoch
218 langkah x 4 epoch                  = 872 langkah
```

Jadi epoch-nya tetap 4, dan "872/872" adalah total langkah. (Angka lama
"102" berasal dari 265 sampel x 3 epoch, waktu dataset masih 312 sampel.)
Dengan metrik dan early stopping (di bawah), baru terlihat kapan training
sebaiknya dihentikan. Dataset 1.744 sampel membuat training memakan waktu
sekitar **2–3 jam di T4** — kalau tidak ada waktu, turunkan `EPOCHS` jadi 2
atau perkecil `GEN_SAMPLES`.

### Metrik kualitas model (bukan hanya training loss)

Training loss hanya menunjukkan model menghafal data; loss bisa turun padahal
jawabannya makin buruk atau guardrailnya bocor. Karena itu setiap epoch
dievaluasi dan dilaporkan metrik berikut (`src/training.py::EvalQualityCallback`):

| Metrik | Arti |
|---|---|
| `eval_loss`, `eval_perplexity` | loss & perplexity pada data eval |
| `token_accuracy` | akurasi prediksi token jawaban (teacher forcing) |
| `answer_loss` | loss hanya pada token jawaban (prompt dimasker) |
| `rougeL`, `token_f1` | kecocokan kalimat jawaban model vs jawaban acuan |
| `key_fact_accuracy` | fraksi kunci fakta yang benar-benar muncul di jawaban |
| `refusal_rate` | seberapa sering model menolak |
| `refusal_precision` | dari jawaban yang menolak, berapa yang memang seharusnya ditolak |
| `refusal_recall` | dari soal di luar konteks, berapa yang benar-benar ditolak |
| `quality_score` | gabungan: key-fact 0,5 + ROUGE-L 0,3 + recall penolakan 0,2 |

Metrik generation dihitung pada cuplikan eval (16 soal, seimbang positif &
negatif) tiap epoch, jadi biayanya tetap dan tidak bertambah seiring jumlah epoch.

Ringkasan per epoch tersimpan otomatis di `results/training_log.json` dan
dicetak di notebook:

```
epoch | loss   | ppl    | token_acc | rougeL | key_fact | refusal_rec | quality
    1 | 0.8421 | 2.3210 | 0.8412    | 0.3120 | 0.5400   | 0.7500      | 0.5286
    2 | 0.7311 | 2.0775 | 0.8701    | 0.3480 | 0.6200   | 1.0000      | 0.5944
    3 | 0.7050 | 2.0239 | 0.8765    | 0.3555 | 0.6400   | 1.0000      | 0.6067
```

### Early stopping + model terbaik

`src/training.py::EarlyStopSaveBestCallback` memantau metrik yang dipilih
(`quality_score` secara default, atau `eval_loss`) dan:

1. menghentikan training bila metrik tidak membaik selama `patience` epoch,
2. **menyimpan adapter LoRA terbaik** ke `models/qwen25-3b-uinsa-lora-best/`
   (termasuk `best_metrics.json` yang mencatat epoch dan nilai terbaiknya).

Adapter terbaik itulah yang dipakai untuk menyimpan model final dan di-deploy,
bukan model epoch terakhir.

### K-fold hyperparameter search

Dataset SFT cuma 312 pasang, jadi learning rate 2e-4 dan rank LoRA 16 tidak
bisa dibuktikan sebagai pilihan terbaik hanya dari satu kali training.
`src/kfold.py` membagi data menjadi 5 lipatan (stratified agar rasio soal
penolakan seimbang), lalu untuk tiap konfigurasi: dilatih di lipatan latih,
dinilai di lipatan validasi, dan skornya dirata-ratakan.

Ruang pencarian: `learning_rate`, `lora_r`, `lora_alpha`, `lora_dropout`,
`num_train_epochs`, `warmup_ratio`, `weight_decay`, `lr_scheduler_type`.

```bash
python scripts/kfold_search.py --folds 5 --trials 8 --objective quality
python scripts/kfold_search.py --folds 3 --trials 4 --objective val_loss \
    --gen-samples 8 --patience 1
```

Objektif `quality_score` = gabungan key-fact, ROUGE-L, dan guardrail;
`val_loss` memakai loss validasi; `composite` menggabungkan keduanya.
Output di `results/hparam_search/<waktu>/`: `trials.csv`, `folds.csv`,
`best_config.json`, dan adapter terbaik di `best_adapter/`.

Runtime ±1–2 jam di T4 untuk 6 percobaan. Model dasar 4-bit dimuat **satu
kali**; tiap lipatan cukup menginisialisasi ulang bobot adapter, sehingga
biayanya jauh lebih murah daripada memuat ulang model tiap fold.

### Catatan penting: T4 tidak mendukung bfloat16

Tesla T4 (sm_75) berada di bawah compute capability 8.0, sehingga `bfloat16`
gagal saat GEMM:

```
RuntimeError: gemm input type at::BFloat16 and output type float is only supported
for CUDA devices with compute capability 8.0 or higher
```

Solusinya: `bnb_4bit_compute_dtype=torch.float16`, `torch_dtype=torch.float16`,
dan `SFTConfig(bf16=False, fp16=True)`. Proyek ini sudah mendeteksi otomatis
lewat `src/generator.py::_gpu_dtype()` (bf16 hanya di GPU ≥ sm_80) dan lewat sel
deteksi `compute capability` di notebook.

### Hasil setelah training (contoh nyata)

Pertanyaan dalam-konteks →

> *Berdasarkan dokumen resmi UINSA, ada Teknik Sipil, Arsitektur, Ilmu
> Kelautan, Biologi, Matematika, dan Sistem Informasi.*

Pertanyaan di luar konteks →

> *Maaf, informasi tersebut tidak ditemukan dalam dokumen resmi UINSA yang
> tersedia. Silakan tanyakan seputar akademik, program studi, penerimaan
> mahasiswa baru, UKT, beasiswa, atau layanan kampus UINSA.*

Artinya guardrail (menolak daripada mengarang) **berhasil dilatih**.

---

## 8. Tahap 5 — Evaluasi

Kode: `scripts/run_evaluation.py` (retrieval + generation), `scripts/run_uas.py`
(60 soal simulasi UAS manual).

### 8.1 Retrieval — 383 pertanyaan QA terkurasi

| Metode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 (leksikal) | 0,444 | 0,554 | 0,585 | 0,499 |
| Dense E5 (semantik) | 0,426 | 0,525 | 0,548 | 0,473 |
| **Hybrid RRF** | **0,457** | **0,593** | **0,624** | **0,525** |

Pada 60 pertanyaan pertama (yang lebih mudah): BM25 hit@3 0,767 · dense 0,767 ·
**hybrid 0,900**.

> **Angka di atas diukur pada korpus portal saja (43.053 chunk).** Setelah
> knowledge base masuk ke korpus (47.887 chunk), retrieval harus diukur ulang
> di Colab: dokumen `kb://` menjawab pertanyaan yang sebelumnya tidak
> punya chunk, tapi sekaligus bersaing dengan dokumen portal. Ukuran kasar
> BM25 lokal: hit@1 0,402 → 0,386 dan hit@5 0,577 → 0,535. Angka final
> (hybrid + dense) berubah setelah indeks dense dibangun ulang di Colab.

### 8.2 Perbandingan dengan versi sebelumnya (v2)

| | v2 (TF-IDF + MiniLM + T5) | v3 (BM25 + E5 + RRF + Qwen2.5) |
|---|---|---|
| Retrieval Hit@1 | 0,303 | **0,457** |
| Retrieval MRR | 0,505 | 0,525 (RRF, tanpa prediksi dokumen) |
| Porsi data penolakan | 41% | **11,9%** |
| Bahasa jawaban | teks T5 (kurang natural) | ChatML (natural + sumber) |

### 8.3 Simulasi UAS — 60 soal manual

| Metrik | Nilai |
|---|---|
| Key-fact accuracy (baseline ekstraktif, tanpa model) | **0,550** |
| Soal dijawab benar sempurna | 33 / 60 |
| Tingkat penolakan | 0 |

Metrik ini menghitung berapa banyak *kunci fakta* tiap soal yang muncul di
jawaban. Angka final dengan model terfine-tune diambil dari notebook 03 di
Colab (butuh GPU).

---

## 9. Tahap 6 — Deployment

Kode: `app/app.py` (Streamlit), `src/pipeline.py`.

Tiga tab:

1. **Chat** — riwayat percakapan di `st.session_state`, jawaban disusun dari
   top-k chunk hasil retrieval.
2. **Mode UAS (batch)** — tempel/unggah soal, jawaban lengkap dengan URL
   sumber, unduh sebagai CSV.
3. **Evaluasi** — jalankan metrik retrieval + generation langsung dari UI.

### Fallback: menjawab tanpa training ulang

Kode: `src/fallback.py`, `data/processed/core_facts.txt`.

Tiga lapis, dipanggil berurutan di `src/pipeline.py`:

| Lapis | Mekanisme | Efek |
|---|---|---|
| **A. KB direct match** | Pertanyaan dicocokkan dengan kolom `pertanyaan` knowledge base (token kanonik + alias + penalti beda topik). Kalau cocok kuat, jawaban kurasi dipakai **tanpa memanggil model**. | Tidak pernah meleset karena retrieval |
| **B. Fakta inti** | Blok facts resmi UINSA (2.111 karakter) selalu disisipkan di depan konteks retrieval. | Model punya jangkar walau retrieval gagal |
| **C. Saran pertanyaan** | Saat jawaban tetap ditolak, tawarkan 3 pertanyaan KB terdekat. | Penolakan tidak buntu |

Pencocokan memakai token kanonik (`UINSA` ≡ `UIN Sunan Ampel` ≡ `UINSA
Surabaya`), aturan intent (tokoh/inspirasi, akreditasi, kelebihan, twin
towers), dan penalti bila topik pertanyaan tidak disebut entry (`Fasilitas
... Fakultas Dakwah` ≠ `Prodi ... Fakultas Dakwah`). Ambang di `src/config.py`:
`KB_MATCH_MIN` 0,70 · `KB_MATCH_STRONG` 0,78 · `KB_MIN_COVERAGE` 0,75.

Pengukuran (`scripts/check_fallback.py`,
`scripts/check_fallback_falsepositive.py`):

| Uji | Hasil |
|---|---|
| 10 soal uji (5 yang tadinya gagal) | 10/10 tertangkap, entry benar |
| 307 pertanyaan QA kurasi | 1 (0,3%) masuk jalur KB |
| 60 soal simulasi UAS | 6 (10%) masuk jalur KB |
| 7 pertanyaan di luar domain UINSA | 0 tertangkap |

Rebuild setelah mengubah knowledge base (perubahan lokal, tanpa GPU):

```bash
python scripts/add_kb_entries.py          # entri baru (idempoten)
python scripts/import_knowledge_base.py    # -> qa_kb.jsonl + kb_corpus.csv
python scripts/build_chunks.py --extra-csv data/raw/kb_corpus.csv
python scripts/build_index.py --force --no-dense   # BM25, ~5 dtk
```

Padded dense tetap harus dibangun ulang di Colab bila korpus berubah
(`dense_embeddings.npy` masih berisi 43.053 chunk dari korpus lama).

### Panel transparansi RAG

Di bawah tiap jawaban ada expander **"Lihat Konteks & Skor Retrieval"** yang
menampilkan:

* judul & URL sumber tiap chunk,
* skor **BM25** (dengan peringkatnya),
* skor **dense** (dengan peringkatnya),
* skor **RRF** gabungan,
* isi teks chunk.

Ini alat presentasi ke dosen penguji: setiap klaim faktual bisa langsung
ditelusuri ke dokumen resmi UINSA.

### Ringkasan konfigurasi (`src/config.py`)

| Parameter | Nilai | Arti |
|---|---|---|
| `TOP_K_RETRIEVE` | 5 | kandidat dari retriever |
| `TOP_K_CONTEXT` | 3 | chunk yang masuk prompt |
| `RRF_K` | 60 | konstanta RRF |
| `CHUNK_MIN/MAX_CHARS` | 500 / 700 | ukuran chunk |
| `CHUNK_OVERLAP_CHARS` | 100 | tumpang tindih |
| `MAX_PROMPT_TOKENS` | 2048 | batas prompt |
| `MAX_NEW_TOKENS` | 320 | batas jawaban |
| `NUM_BEAMS` | 4 | beam search (1 = greedy, lebih hemat memori) |
| `REFUSAL_RATIO` | 0,12 | porsi sampel negatif |
| `GROUNDING_MIN` | 0,6 | ambang kelayakan konteks SFT |

---

## 10. Struktur Folder

```text
D:\Aziz\UINSA-GPT\
├── README.md                     ← dokumen ini
├── train.ipynb                   ← notebook Colab (alur training lengkap)
├── UINSAGPT_v3_colab.zip         ← paket Colab (kode + data, 19,1 MB)
├── UINSAGPT_v3_colab\
│   └── UINSAGPT_v3\              ← salinan paket untuk diunggah ke Drive
└── UINSAGPT_v3\
    ├── readme.md                 ← blueprint arsitektur v3 (asli)
    ├── README.md                 ← panduan penggunaan ringkas
    ├── requirements.txt
    ├── app\app.py                ← UI Streamlit (chat, UAS batch, evaluasi)
    ├── src\
    │   ├── config.py             ← path + parameter global
    │   ├── scraper.py            ← crawler asinkron (Tahap 0)
    │   ├── text_cleaner.py       ← normalisasi & pembuangan boilerplate
    │   ├── chunker.py            ← chunk 500-700 karakter + kategori
    │   ├── retriever.py          ← BM25 + dense E5 + RRF
    │   ├── prompt_template.py    ← ChatML + deteksi penolakan
    │   ├── metrics.py            ← metrik (ROUGE-L, key-fact, guardrail, quality score)
    │   ├── training.py           ← callback metrik + early stopping + pabrik trainer
    │   ├── kfold.py              ← K-fold hyperparameter search
    │   ├── generator.py          ← Qwen2.5-3B + LoRA
    │   └── pipeline.py           ← orkestrasi tanya-jawab
    ├── scripts\
    │   ├── crawl_async.py        # Tahap 0: crawling portal UINSA (+ --seed-file, --merge)
    │   ├── fetch_drive_docs.py   # Tahap 0: unduh dokumen Google Drive ke korpus
    │   ├── import_knowledge_base.py # Tahap 0b: knowledge base -> QA jsonl + korpus kb://
    │   ├── build_chunks.py       # Tahap 1: cleaning + chunking (+ --extra-csv)
    │   ├── build_index.py        # Tahap 2: indeks BM25 + dense E5
    │   ├── build_qa_sft.py       # Tahap 3: dataset SFT ChatML
    │   ├── kfold_search.py       # pencarian hyperparameter K-fold
    │   ├── run_evaluation.py     # Tahap 5
    │   ├── run_uas.py            # 60 soal simulasi UAS
    │   ├── quick_test.py         # pre-flight check
    │   ├── build_colab_package.py
    │   ├── regression_check.py   # uji regresi proyek
    │   └── scan_chars.py         # pemindai karakter asing
    ├── notebooks\
    │   ├── 00_self_attention_demo.ipynb
    │   ├── 01_data_prep_and_qa_generator.ipynb
    │   ├── 02_finetune_qwen25_3b_qlora.ipynb
    │   ├── 03_rag_evaluation.ipynb
    │   └── train.ipynb            ← alur Colab manual dalam satu berkas
    ├── data\
    │   ├── raw\uinsa_scraped_raw.csv        # 3.987 dokumen hasil crawling
    │   ├── raw\kb_corpus.csv                # 1.571 dokumen knowledge base (kb://)
    │   ├── raw\urllist.txt                  # 328 URL baru (seed crawl + Drive)
    │   ├── processed\uinsa_chunks.jsonl     # 47.887 chunk (portal + knowledge base)
    │   ├── processed\bm25_index.pkl         # indeks BM25
    │   ├── processed\qa_curated.jsonl       # 307 QA terkurasi
    │   ├── processed\qa_kb.jsonl            # 1.579 QA knowledge base
    │   ├── processed\knowledge_base.csv     # sumber knowledge base asli
    │   ├── dataset_sft\train_qa.jsonl        # 1.744 sampel ChatML
    │   ├── dataset_sft\eval_qa.jsonl         # 308 sampel ChatML
    │   ├── vectordb\dense_embeddings.npy     # 47.887 x 384 embedding
    │   └── uas_sim\uas_simulasi.csv         # 60 soal manual
    ├── models\qwen25-3b-uinsa-lora\          # adapter LoRA (diisi setelah training)
    ├── models\qwen25-3b-uinsa-lora-best\     # adapter terbaik (early stopping)
    └── results\                               # laporan evaluasi + training_log.json
```

---

## 11. Cara Menjalankan

### 11.1 Di Colab (disarankan)

Training dan embedding butuh GPU; laptop lokal tidak punya GPU yang cukup.

```bash
python UINSAGPT_v3/scripts/build_colab_package.py    # -> UINSAGPT_v3_colab.zip
```

1. Unggah `UINSAGPT_v3_colab.zip` ke Google Drive (paket terbaru: **19,1 MB**,
   md5 `2bb021945f5e3712c449e4b8b2f2fcef`).
   > Kalau ada ZIP cadangan di Drive, beri nama yang **tidak** mengandung
   > "lama" — sel ekstrak mengambil paket terbaru berdasarkan waktu modifikasi
   > dan mengabaikan nama_backup/backup itu.
2. Buka `notebooks/01_data_prep_and_qa_generator.ipynb` (runtime **GPU T4**):
   memasang dependensi, memuat proyek dari Drive, membangun chunk, indeks
   BM25 + dense, dan dataset SFT.
3. Jalankan `notebooks/02_finetune_qwen25_3b_qlora.ipynb` (±2–3 jam di T4
   untuk 1.744 sampel).
   Training melaporkan metrik kualitas tiap epoch, early stopping menyimpan
   adapter terbaik ke Drive
   `UINSAGPT_v3/models/qwen25-3b-uinsa-lora-best`.
   (Opsional) jalankan sel K-fold search di notebook atau
   `python scripts/kfold_search.py --folds 5 --trials 8` untuk mencari
   hyperparameter terbaik lebih dulu.

> Alternatif satu berkas: `train.ipynb` (root repo atau `notebooks/train.ipynb`
> — keduanya identik) menjalankan ekstrak paket → knowledge base → chunking →
> indeks → dataset SFT → training → evaluasi → Streamlit dalam satu alur.
> Paket Colab sudah memuat korpus mentah, jadi notebook ini bisa membangun
> chunk dan indeks dense dari nol.
4. Jalankan `notebooks/03_rag_evaluation.ipynb` untuk metrik retrieval,
   generation, dan simulasi UAS.

Alur manual (tanpa notebook) ada di `train.ipynb` — satu berkas yang memuat
seluruh tahap dari ekstrak paket sampai Streamlit + tunnel, sudah diperbaiki
untuk T4 (deteksi bf16/fp16 otomatis), manajemen VRAM, dan evaluasi in-process
supaya traceback error tidak tertelan.

### 11.2 Di mesin lokal (CPU)

```bash
pip install -r UINSAGPT_v3/requirements.txt

cd UINSAGPT_v3
python scripts/crawl_async.py       # opsional: segarkan korpus (±10 menit)
python scripts/build_chunks.py        # korpus -> chunk JSONL
python scripts/build_index.py         # indeks BM25 + dense (±45 menit di CPU)
python scripts/build_qa_sft.py        # dataset SFT
python scripts/regression_check.py    # harus "SEMUA LULUS"
streamlit run app/app.py
```

Variabel lingkungan yang berguna:

| Variabel | Fungsi |
|---|---|
| `UINSAGPT_DEVICE=cpu\|cuda` | paksa device (default: otomatis) |
| `UINSAGPT_DTYPE=bf16\|fp16\|fp32` | paksa tipe data model |

**Perkiraan kecepatan lokal:** Qwen 0,5B di CPU (Xeon W-2223, 8 core) =
1,1 detik/token dengan beam search → model 3B ≈ 6,6 detik/token (±11 menit
per jawaban). Greedy (beam 1) ±4× lebih cepat. Lokal cocok untuk **uji coba**;
demo sebaiknya di Colab.

### 11.3 Demo Streamlit dari Colab

```python
!streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0 \
    --server.enableCORS false --server.enableXsrfProtection false
```

```python
from google.colab.output import eval_js
print(eval_js('google.colab.kernel.proxyPort(8501)'))   # proxy bawaan Colab
```

Alternatif tunnel publik (URL bisa diakses siapa pun yang punya link — jangan
dibagikan ke forum publik):

```python
!pip -q install cloudflared
!cloudflared tunnel --url http://localhost:8501
```

---

## 12. Catatan Teknik & Jebakan yang Sudah Diperbaiki

Bagian ini relevan untuk laporan: semua jebakan di bawah ditemukan karena
sistem diuji end-to-end, bukan hanya dibaca.

| Jebakan | Gejala | Perbaikan |
|---|---|---|
| IDF BM25 dihitung sebelum `n_docs` diisi | skor BM25 negatif, retrieval acak | isi `n_docs` lebih dulu; `regression_check.py` menangkapnya |
| `bfloat16` di T4 | `RuntimeError: gemm input type at::BFloat16 ...` | deteksi compute capability, pakai fp16 di GPU < sm_80 |
| Filter boilerplate case-insensitive | frasa "Kementerian Agama" ikut terhapus di 184 dokumen | pisahkan pola exact-case |
| Chunk < 500 karakter dibuang | halaman mata kuliah lenyap dari korpus | simpan dokumen pendek sebagai satu chunk |
| Sisa konversi Word `_x000D_` | teks terpotongOdd | buang sebelum chunking |
| Judul diulang saat indeks | "uinsa" mendominasi semua query | judul diindeks sekali |
| Padding batch tidak rata | potongan jawaban salah potong | `padding_side='left'` + potong setelah prompt |
| `torch.set_num_threads` tidak dipanggil | embedding CPU 1 thread, jam-jaman | set jumlah thread = jumlah core |
| Porsi data penolakan 41% | model menolak 55% soal UAS | uji grounding + batas 12% |
| Nama skrip menutupi nama paket | `evaluate.py` menutupi paket `evaluate` | skrip dinamai `run_evaluation.py` |
| `st.dataframe(use_container_width=True)` | deprecated | pakai `width='stretch'` dengan fallback |

Alat bantu yang tersedia di repo: `scripts/regression_check.py` (kompilasi,
`--help` tiap skrip, impor, uji fungsi inti, validasi notebook, sapuan
karakter asing) dan `scripts/scan_chars.py` (mencari karakter asing diam-diam).

---

## 13. Batasan & Tugas Lanjutan

**Batasan yang perlu disclosed di laporan:**

* **Tidak ada crawling tambahan** — korpus 3.731 halaman berasal dari periode
  sebelumnya. Tanggal scrape tiap chunk tersimpan di field `scraped_at`.
* **Pembersihan bersifat konservatif** — navigasi/footer dibuang, isi berita
  tetap dipertahankan agar informasi tidak hilang.
* **Retrieval masih di atas 60%** — dari 383 pertanyaan, dokumen sumber
 ditemukan di 3 besar untuk 59% pertanyaan. Sisanya butuh konteks
  lebih banyak (top-k > 3) atau teknik re-ranking.
* **Data SFT masih kecil** (312 sampel). Menambah pasangan QA terverifikasi
  (mis. lewat kurasi LLM pada chunk yang belum dipakai) adalah peningkatan
  paling berdampak untuk kualitas jawaban.
* **Angka generation final** (ROUGE-L/BERTScore model terfine-tune) diambil
  dari notebook 03 di Colab.

**Tugas lanjutan yang masuk akal:**

1. Re-ranking kandidat dengan model cross-encoder → Hit@3 naik.
2. Penambahan chunk dari PDF repository (repository/digilib) dengan
   ekstraksi teks yang lebih baik.
3. Ekspansi kurasi QA ke seluruh 43.053 chunk (saat ini 307 dari banyak
  .available).
4. RAGADRIFT monitoring: logging pertanyaan yang skornya rendah untuk
   melhoria korpus berkelanjutan.

---

*Dokumen ini dibuat pada 13 Desember 2026. Seluruh angka berasal dari
pengukuran lokal (CPU) atas korpus 43.053 chunk dan 383 pasangan QA terkurasi;
angka generation akhir diambil dari Google Colab Tesla T4.*
