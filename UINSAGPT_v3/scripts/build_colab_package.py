"""Bangun paket Colab v3: salin berkas proyek ke UINSAGPT_v3_colab/ lalu zip.

Paket berisi kode + korpus chunk + dataset SFT (tanpa model dan tanpa
embedding, karena keduanya dibuat ulang di Colab).

  python scripts/build_colab_package.py
  python scripts/build_colab_package.py --no-zip
"""

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

POLA = [
    'README.md',
    'requirements.txt',
    '.gitignore',
    'app/*.py',
    'scripts/*.py',
    'src/*.py',
    'notebooks/*.ipynb',
    'data/processed/*.jsonl',
    'data/processed/uinsa_chunks.jsonl',
    'data/processed/*.csv',
    'data/processed/*.txt',
    'data/dataset_sft/*.jsonl',
    'data/uas_sim/*.csv',
    'data/raw/*.csv',
    'data/raw/*.txt',
]

KECUALI = {
    '__pycache__', 'models', 'outputs', 'results', 'vectordb', '.git', 'venv',
    '.ipynb_checkpoints', 'drive',
}

KECUALI_NAMA = {
    'qa_all_draft.jsonl',
}


def salin(repo: Path, tujuan: Path) -> list:
    """Salin berkas sesuai POLA, buang sisa versi lama."""
    if tujuan.exists():
        shutil.rmtree(tujuan)
    tujuan.mkdir(parents=True)

    disalin = []
    for pola in POLA:
        for src in sorted(repo.glob(pola)):
            rel = src.relative_to(repo)
            if any(bagian in KECUALI for bagian in rel.parts):
                continue
            if src.name in KECUALI_NAMA:
                continue
            if not src.is_file():
                continue
            dst = tujuan / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            disalin.append(rel.as_posix())
    return disalin


def buat_zip(tujuan: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(tujuan.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                z.write(f, f.relative_to(tujuan.parent))
    return zip_path


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for blok in iter(lambda: fh.read(1 << 20), b''):
            h.update(blok)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='Susun paket Colab UINSAGPT v3')
    ap.add_argument('--no-zip', action='store_true')
    ap.add_argument('--keluar', default=None,
                    help='folder tujuan (default: ../UINSAGPT_v3_colab/UINSAGPT_v3)')
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    tujuan = Path(args.keluar).resolve() if args.keluar else \
        repo.parent / 'UINSAGPT_v3_colab' / 'UINSAGPT_v3'

    files = salin(repo, tujuan)
    print('Paket Colab: %d berkas -> %s' % (len(files), tujuan))

    if not args.no_zip:
        zip_path = repo.parent / 'UINSAGPT_v3_colab.zip'
        buat_zip(tujuan, zip_path)
        print('ZIP: %s (%.2f MB, md5 %s)'
              % (zip_path.name, zip_path.stat().st_size / 1e6, md5(zip_path)))


if __name__ == '__main__':
    main()
