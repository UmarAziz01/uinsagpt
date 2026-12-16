"""Validasi matcher fallback: quanto sering pertanyaan lain ikut tertangkap?

Mengukur:
  1. Sanity: setiap pertanyaan KB harus cocok dengan dirinya sendiri.
  2. Curated QA + UAS: berapa yang jadi jalur KB, dan apakah entry yang
     dipilihnya memang-topik yang sama.
  3. Pertanyaan di luar domain UINSA: harus TIDAK tertangkap.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.fallback import FallbackEngine

OUT_OF_DOMAIN = [
    'Bagaimana cara membuat playlist di Spotify?',
    'Berapa harga iPhone terbaru?',
    'Jelaskan algoritma bubble sort',
    'Apa itu fotosintesis?',
    'Siapa win Nobel Prize 2024?',
    'Bagaimana cara membuat nasi goreng yang benar?',
    'Kapan perang dunia kedua berakhir?',
]


def main():
    fb = FallbackEngine()
    rng = random.Random(42)

    # 1. sanity: entri KB harus cocok dengan dirinya sendiri
    gagal = []
    for e in fb.entries:
        m = fb.best(e['pertanyaan'], min_score=C.KB_MATCH_STRONG,
                    min_coverage=0.6)
        if m is None or m.entry['id'] != e['id']:
            gagal.append((e['id'], e['pertanyaan'][:60],
                          m.entry['id'] if m else None))
    print('1. sanity entri KB: %d/%d cocok dengan dirinya sendiri'
          % (len(fb.entries) - len(gagal), len(fb.entries)))
    for g in gagal[:5]:
        print('   gagal:', g)

    # 2. pertanyaan kurasi
    rows = [json.loads(l) for l in open(C.QA_CURATED, encoding='utf-8') if l.strip()]
    hits, sample = 0, []
    for r in rows:
        m = fb.best(r['pertanyaan'], min_score=C.KB_MATCH_STRONG)
        if m is not None:
            hits += 1
            if len(sample) < 12:
                sample.append((r['pertanyaan'][:58], m.entry['id'],
                               m.entry['pertanyaan'][:58], round(m.score, 2)))
    print('\n2. QA kurasi: %d/%d (%.0f%%) ambil jalur KB'
          % (hits, len(rows), 100.0 * hits / max(len(rows), 1)))
    for s in sample:
        print('   Q: %s\n     -> [%s] %s (%.2f)' % s)

    # 3. soal UAS
    uas = C.UAS_SIM_CSV
    if uas.exists():
        import pandas as pd
        df = pd.read_csv(uas, encoding='utf-8')
        col = 'pertanyaan' if 'pertanyaan' in df.columns else df.columns[0]
        qs = [str(q) for q in df[col].dropna().tolist()]
        uh = 0
        for q in qs:
            m = fb.best(q, min_score=C.KB_MATCH_STRONG)
            if m is not None:
                uh += 1
                print('   Q: %s' % q[:60])
                print('     -> [%s] %s (%.2f)'
                      % (m.entry['id'], m.entry['pertanyaan'][:55], m.score))
        print('\n3. soal UAS: %d/%d (%.0f%%) ambil jalur KB'
              % (uh, len(qs), 100.0 * uh / max(len(qs), 1)))

    # 4. di luar domain
    print('\n4. pertanyaan di luar domain (harus tidak tertangkap):')
    for q in OUT_OF_DOMAIN:
        m = fb.best(q, min_score=C.KB_MATCH_STRONG)
        print('   %-45s -> %s' % (q[:45],
                                  ('[%s] %s' % (m.entry['id'], m.entry['pertanyaan'][:40]))
                                  if m else 'tidak tertangkap (bagus)'))


if __name__ == '__main__':
    main()
