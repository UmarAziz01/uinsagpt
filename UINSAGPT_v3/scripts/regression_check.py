"""Regresi akhir: kompilasi semua berkas, uji --help, uji impor, uji fungsi inti.

Dijalankan sebelum menyatakan pekerjaan selesai. Semua skrip harus bisa
dikompilasi, menampilkan bantuan CLI, dan modulnya bisa diimpor tanpa
menjalankan pipeline berat.
"""

import io
import json
import subprocess
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

SKRIP = sorted(p for p in (REPO / 'scripts').glob('*.py')
               if p.name not in ('__init__.py', 'regression_check.py'))
MODUL = sorted((REPO / 'src').glob('*.py'))
APP = REPO / 'app' / 'app.py'


def main():
    gagal = 0

    print('=== 1. kompilasi semua berkas ===')
    files = SKRIP + MODUL + [APP]
    p = subprocess.run([PY, '-m', 'py_compile'] + [str(f) for f in files],
                       capture_output=True, text=True, cwd=str(REPO))
    if p.returncode != 0:
        gagal += 1
        print('GAGAL:\n' + p.stderr)
    else:
        print('OK  %d berkas terkompilasi' % len(files))

    print('\n=== 2. --help tiap skrip ===')
    for s in SKRIP:
        p = subprocess.run([PY, str(s), '--help'], capture_output=True,
                           text=True, cwd=str(REPO), timeout=300)
        if p.returncode != 0:
            gagal += 1
            print('GAGAL %-28s %s' % (s.name, p.stderr.strip().split('\n')[-1][:90]))
        else:
            print('OK   %s' % s.name)

    print('\n=== 3. impor modul ===')
    kode = ('import sys; sys.path.insert(0, %r);'
            'import src.config, src.text_cleaner, src.chunker, src.retriever,'
            'src.prompt_template, src.generator, src.pipeline, src.scraper;'
            'print("impor ok")' % str(REPO))
    p = subprocess.run([PY, '-c', kode], capture_output=True, text=True,
                       cwd=str(REPO), timeout=300)
    if p.returncode != 0:
        gagal += 1
        print('GAGAL:\n' + p.stderr[-800:])
    else:
        print('OK  ', p.stdout.strip())

    print('\n=== 4. fungsi inti ===')
    kode = (
        'import sys; sys.path.insert(0, %r)\n'
        'from src.text_cleaner import clean_text, extract_title, tokenize\n'
        'from src.chunker import chunk_text\n'
        'from src.prompt_template import build_user_message, format_context\n'
        'from src.retriever import BM25Index\n'
        'assert clean_text("Judul  - UINSA  isi   teks") == "isi teks", clean_text("Judul  - UINSA  isi   teks")\n'
        'assert extract_title("Fakultas Saintek - UINSA isi") == "Fakultas Saintek"\n'
        'assert tokenize("UKT 4.0 S1") == ["ukt", "4", "0", "s1"], tokenize("UKT 4.0 S1")\n'
        'ch = chunk_text("Kalimat satu. " * 200)\n'
        'assert ch and all(200 <= len(c) <= 800 for c in ch), [len(c) for c in ch][:5]\n'
        'idx = BM25Index().fit([tokenize("fakultas saintek prodi teknik sipil"),'
        ' tokenize("ukt golongan satu rp 1.500.000")])\n'
        's = idx.get_scores("prodi teknik sipil")\n'
        'assert s[0] > s[1], s\n'
        'msg = build_user_message("Apa prodi Saintek?", [{"text": "isi chunk", "url": "https://uinsa.ac.id/x"}])\n'
        'assert "Konteks Dokumen:" in msg and "Pertanyaan:" in msg\n'
        'print("fungsi inti ok")\n' % str(REPO)
    )
    p = subprocess.run([PY, '-c', kode], capture_output=True, text=True,
                       cwd=str(REPO), timeout=300)
    if p.returncode != 0:
        gagal += 1
        print('GAGAL:\n' + p.stderr[-800:])
    else:
        print('OK  ', p.stdout.strip())

    print('\n=== 5. notebook valid sebagai JSON ===')
    for nb in sorted((REPO / 'notebooks').glob('*.ipynb')):
        try:
            d = json.loads(nb.read_text(encoding='utf-8'))
            n = len(d['cells'])
            for c in d['cells']:
                if c['cell_type'] != 'code':
                    continue
                # Sel magic Colab (!pip, %cd ...) bukan Python; dilewati.
                src = ''.join(c['source'])
                if src.lstrip().startswith(('!', '%')):
                    continue
                compile(src, '<nb>', 'exec')
            print('OK   %-42s %d sel' % (nb.name, n))
        except Exception as e:
            gagal += 1
            print('GAGAL %s: %s' % (nb.name, e))

    print('\n=== 6. karakter asing ===')
    p = subprocess.run([PY, str(REPO / 'scripts' / 'scan_chars.py')],
                       capture_output=True, text=True, cwd=str(REPO))
    baris = [l for l in p.stdout.split('\n') if 'Total karakter' in l]
    print(baris[0] if baris else p.stdout[-200:])

    print('\n%s' % ('SEMUA LULUS' if gagal == 0 else 'ADA %d KEGAGALAN' % gagal))
    return 1 if gagal else 0


if __name__ == '__main__':
    sys.exit(main())
