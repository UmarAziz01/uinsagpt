"""Tambah entri knowledge base dengan rumusan pertanyaan yang sering dipakai.

Idempoten: aman dijalankan berulang kali (entri lama diganti, bukan diduplikasi).
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

KB_PATH = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'knowledge_base.csv'
MIRROR = Path(__file__).resolve().parents[3] / 'UinsaGPT_Knowledge_Base_Final_1571.csv'
TANGGAL = '2026-12-16'

ENTRI = [
    ('U1574', 'Sejarah', 'Kapan UINSA didirikan?',
     "UINSA berakar dari IAIN Sunan Ampel. IAIN Cabang Surabaya didirikan pada "
     "28 Oktober 1961 berdasarkan SK Menteri Agama No. 17/1961, lalu diresmikan "
     "sebagai IAIN Sunan Ampel Surabaya yang mandiri pada 5 Juli 1965 melalui SK "
     "Menteri Agama No. 20/1965, dan 5 Juli itu ditetapkan sebagai hari lahir "
     "UINSA. Pada 1 Oktober 2013 statusnya meningkat menjadi UIN Sunan Ampel "
     "melalui Perpres No. 65/2013.",
     'Portal resmi UINSA (halaman Fakultas Ushuluddin dan Filsafat); Pedoman Akademik UINSA'),
    ('U1575', 'Tokoh', 'Siapa tokoh yang menjadi inspirasi nama UINSA?',
     "Nama UINSA diambil dari Sunan Ampel, yaitu Raden Rahmatullah, tokoh Wali "
     "Songo yang dikenal memiliki pusat pendidikan di kawasan Ampel Denta, "
     "Surabaya.",
     'Kajian sejarah UINSA; portal resmi UINSA'),
    ('U1576', 'Lokasi', 'Di mana lokasi kampus UINSA?',
     "UINSA punya tiga lokasi kampus. Kampus Ahmad Yani berada di Jl. Ahmad Yani "
     "No. 117, Jemur Wonosari, Wonocolo, Surabaya. Kampus Gunung Anyar berada di "
     "Jl. Dr. Ir. H. Soekarno No. 682, Gunung Anyar, Surabaya. Selain itu "
     "Fakultas Ushuluddin berada di Kediri, yang didirikan pada 1964.",
     'Portal resmi UINSA; MyUINSA'),
    ('U1577', 'Program Studi',
     'Apa saja program studi yang tersedia di Fakultas Sains dan Teknologi UINSA?',
     "Fakultas Sains dan Teknologi UINSA memiliki tujuh program studi sarjana: "
     "Matematika, Arsitektur, Sistem Informasi, Ilmu Kelautan, Teknik "
     "Lingkungan, Teknik Sipil, dan Biologi.",
     'MyUINSA'),
    ('U1579', 'Pimpinan', 'Siapa rektor UINSA?',
     "Rektor UIN Sunan Ampel Surabaya periode 2026-2030 adalah "
     "Prof. Masdar Hilmy, S.Ag., M.A., Ph.D. Ia dilantik pada "
     "15 Oktober 2026.",
     'Berita pelantikan Rektor UINSA 2026; data dosen UINSA'),
    ('U1578', 'Integrasi Keilmuan', 'Apa itu konsep Integrated Twin Towers UINSA?',
     "Integrated Twin Towers adalah paradigma pengembangan keilmuan UINSA yang "
     "disebut menara kembar tersambung. Dalam paradigm ini ilmu pengetahuan agama "
     "(Islam) tidak lagi terpisah secara dikotomis dengan ilmu pengetahuan umum, "
     "melainkan dipadukan secara harmonis. Paradigma ini menjadi landasan "
     "pengembangan kurikulum seluruh fakultas, dari Fakultas Ushuluddin dan "
     "Filsafat yang memadukan ilmu keislaman klasik dengan ilmu hukum modern "
     "hingga Fakultas Sains dan Teknologi yang memadukan data murni dengan "
     "nilai-nilai keislaman. Wujud fisiknya adalah gedung kembar di Kampus Ahmad "
     "Yani, salah satunya Gedung KH. Mahrus Aly yang sembilan lantai.",
     'Portal resmi UINSA (halaman Fakultas); Universitas Islam Negeri Sunan Ampel'),
]


def clean(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', str(s).lower())).strip()


def main():
    kb = pd.read_csv(KB_PATH, encoding='utf-8')
    baru = []
    for id_, kategori, pertanyaan, jawaban, sumber in ENTRI:
        baru.append({'id': id_, 'kategori': kategori, 'pertanyaan': pertanyaan,
                     'jawaban': jawaban, 'sumber': sumber, 'last_updated': TANGGAL,
                     'pertanyaan_clean': clean(pertanyaan),
                     'jawaban_clean': clean(jawaban)})
    ids = {r['id'] for r in baru}
    kb = kb[~kb['id'].isin(ids)]
    kb = pd.concat([kb, pd.DataFrame(baru)], ignore_index=True)
    kb.to_csv(KB_PATH, index=False, encoding='utf-8')
    kb.to_csv(MIRROR, index=False, encoding='utf-8')
    print('knowledge base: %d baris (+%d entri baru)' % (len(kb), len(baru)))
    for r in baru:
        print('  [%s] %s' % (r['id'], r['pertanyaan']))


if __name__ == '__main__':
    main()
