"""Tahap 3 v3: susun dataset SFT gaya ChatML untuk Qwen2.5.

Sumber pasangan tanya-jawab: data/processed/qa_curated.jsonl (hasil kurasi
LLM pada proyek sebelumnya, sudah dijaga agar factually grounded). Yang
dibuat ulang di sini adalah konteksnya: konteks diambil dari retriever
hybrid yang sama seperti saat inferensi, sehingga pola latih dan pakai sama.

Output: data/dataset_sft/train_qa.jsonl, eval_qa.jsonl, all_qa.jsonl
        tiap baris: {"messages": [system, user, assistant], ...}
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.fallback import FallbackEngine  # noqa: E402
from src.prompt_template import format_context  # noqa: E402
from src.retriever import HybridRetriever, load_chunks  # noqa: E402

SYSTEM_PROMPT = C.SYSTEM_PROMPT
REFUSAL_ANSWER = C.REFUSAL_ANSWER

_STOP = {'yang', 'dan', 'di', 'dari', 'untuk', 'pada', 'dengan', 'itu', 'ini',
         'atau', 'adalah', 'pada', 'dalam', 'sebagai', 'oleh', 'akan', 'tidak',
         'atau', 'juga', 'atau', 'bagi', 'agar', 'sudah', 'telah', 'lebih'}


def _tokens(text):
    words = re.findall(r'[a-z0-9]+', str(text).lower())
    return [w for w in words if w not in _STOP and len(w) > 2]


def _grounding_score(kunci_fakta, context):
    """Berapa banyak kunci fakta yang benar-benar muncul di konteks."""
    facts = [f.strip() for f in str(kunci_fakta or '').split(';') if f.strip()]
    if not facts:
        return 1.0
    ctx = context.lower()
    found = 0
    for fact in facts:
        words = _tokens(fact)
        if not words:
            continue
        hit = sum(1 for w in words if w in ctx) / len(words)
        if hit >= 0.8:
            found += 1
    return found / len(facts)


def _context_from_legacy_input(input_text):
    """Ambil konteks lama dari kolom input_text v2 (dipakai sebagai jangkar)."""
    m = re.search(r'Konteks:\s*(.+)$', str(input_text or ''), re.S)
    return m.group(1).strip() if m else ''


def _best_anchor_chunk(chunks_by_url, url, legacy_context, kunci_fakta=None):
    """Chunk dari dokumen sumber yang paling memuat kunci fakta pertanyaan.

    Chunking v3 berbeda dari v2, sehingga jangkar dicari lewat isi kunci
    fakta (bukan id chunk): cari potongan dalam dokumen sumber yang memuat
    kunci fakta, lalu bandingkan dengan kemiripan konteks lama.
    """
    candidates = chunks_by_url.get(url) or []
    if not candidates:
        return None

    facts = [f.strip() for f in str(kunci_fakta or '').split(';') if f.strip()]
    if facts:
        best, best_score = None, 0.0
        for c in candidates:
            low = c['text'].lower()
            words = set()
            for fact in facts:
                words.update(_tokens(fact))
            if not words:
                continue
            score = sum(1 for w in words if w in low) / len(words)
            if score > best_score:
                best, best_score = c, score
        if best is not None and best_score > 0:
            return best

    if not legacy_context:
        return candidates[0]
    want = set(_tokens(legacy_context))
    if not want:
        return candidates[0]
    best, best_score = None, 0.0
    for c in candidates:
        have = set(_tokens(c['text']))
        if not have:
            continue
        score = len(want & have) / len(want)
        if score > best_score:
            best, best_score = c, score
    return best or candidates[0]


def _answer_block(answer, url):
    """Jawaban akhir model: gaya baku + rujukan sumber (blueprint Tahap 3)."""
    answer = ' '.join(str(answer).split())
    if not answer:
        answer = REFUSAL_ANSWER
    teks = 'Berdasarkan dokumen resmi UINSA, ' + answer[0].lower() + answer[1:] \
        if answer and not answer.lower().startswith('berdasarkan') else answer
    if url:
        teks += '\n\nSumber referensi: %s' % url
    return teks


def _sample(messages, meta):
    out = {'messages': messages}
    out.update(meta)
    return out


def _anchor_from_corpus(row, retriever, chunks, top_n=40):
    """Cari chunk terbaik di korpus yang memuat kunci fakta pertanyaan.

    Dipakai untuk baris yang tidak punya sumber_url (mis. knowledge base):
    retriever mungkin tidak mengembalikan chunk yang tepat, jadi dicari
    langsung lewat BM25 pada seluruh korpus.
    """
    facts = [f.strip() for f in str(row.get('kunci_fakta') or '').split(';') if f.strip()]
    if not facts:
        return None
    try:
        scores = retriever.bm25.get_scores(row['pertanyaan'])
    except Exception:
        return None
    order = np.argsort(-scores)[:top_n]
    best, best_score = None, 0.0
    for idx in order:
        text = chunks[int(idx)]['text'].lower()
        found = 0
        for fact in facts:
            words = [w for w in fact.lower().split() if len(w) > 2]
            if not words:
                continue
            if sum(1 for w in words if w in text) / len(words) >= 0.8:
                found += 1
        score = found / len(facts)
        if score > best_score:
            best, best_score = chunks[int(idx)], score
    return best if best_score > 0 else None


def build_dataset(qa_path=None, out_dir=None, train_ratio=0.85, seed=42,
                  top_k_context=None, refusal_ratio=None, use_dense=True,
                  kb_path=None, use_kb=True):
    """Bangun dataset SFT dari QA terkurasi dan knowledge base."""
    qa_path = Path(qa_path or C.QA_CURATED)
    out_dir = Path(out_dir or C.DATASET_SFT)
    top_k_context = C.TOP_K_CONTEXT if top_k_context is None else top_k_context
    refusal_ratio = C.REFUSAL_RATIO if refusal_ratio is None else refusal_ratio
    rng = random.Random(seed)

    rows = [json.loads(l) for l in open(qa_path, encoding='utf-8') if l.strip()]
    for r in rows:
        r['_sumber'] = 'kurasi'
    n_kurasi = len(rows)

    if use_kb:
        kb_path = Path(kb_path or (C.PROCESSED / 'qa_kb.jsonl'))
        if kb_path.exists():
            kb_rows = [json.loads(l) for l in open(kb_path, encoding='utf-8')
                       if l.strip()]
            for r in kb_rows:
                r['_sumber'] = 'knowledge base'
            rows.extend(kb_rows)
        else:
            print('[sft] knowledge base tidak ditemukan di %s, dilewati' % kb_path)

    chunks = load_chunks()
    chunks_by_url = {}
    for c in chunks:
        chunks_by_url.setdefault(c['url'], []).append(c)

    retriever = HybridRetriever(chunks=chunks, use_dense=use_dense)
    # Blok fakta inti selalu ada di konteks saat inferensi, jadi harus ada
    # juga di konteks latih agar pola latih dan pakai sama.
    core = FallbackEngine().core_chunk()
    questions = [r['pertanyaan'] for r in rows]
    hits_batch = retriever.search_batch(questions, k=max(top_k_context + 2, 5))

    samples, laporan = [], {'total': 0, 'grounded': 0, 'anchored': 0, 'ungrounded': [],
                            'dropped': 0, 'n_kurasi': n_kurasi,
                            'n_knowledge_base': len(rows) - n_kurasi,
                            'grounded_kurasi': 0, 'grounded_kb': 0}
    konteks_per_sampel = []
    for r, hits in zip(rows, hits_batch):
        ctx = [h['chunk'] for h in hits[:top_k_context]]
        konteks = format_context(([core] if core else []) + ctx)
        grounding = _grounding_score(r.get('kunci_fakta'), konteks)

        if grounding < C.GROUNDING_MIN:
            anchor = _best_anchor_chunk(chunks_by_url, r.get('sumber_url'),
                                        _context_from_legacy_input(r.get('input_text')),
                                        r.get('kunci_fakta'))
            if anchor is None and not r.get('sumber_url'):
                # Baris knowledge base tidak punya sumber_url; cari anchor
                # di seluruh korpus.
                anchor = _anchor_from_corpus(r, retriever, chunks)
            if anchor is not None and anchor not in ctx:
                ctx = ctx[:top_k_context - 1] + [anchor]
                konteks = format_context(([core] if core else []) + ctx)
                grounding = _grounding_score(r.get('kunci_fakta'), konteks)
                laporan['anchored'] += 1

        if grounding < C.GROUNDING_MIN:
            # Jawabannya memang tidak ada di korpus. Melatih model memakai
            # pasangan seperti ini teaches równania jawaban di luar konteks.
            laporan['dropped'] += 1
            laporan['ungrounded'].append({'pertanyaan': r['pertanyaan'],
                                          'grounding': round(grounding, 2)})
            continue

        laporan['grounded'] += 1
        if r.get('_sumber') == 'knowledge base':
            laporan['grounded_kb'] += 1
        else:
            laporan['grounded_kurasi'] += 1
        user = 'Konteks Dokumen:\n%s\n\nPertanyaan: %s' % (konteks, r['pertanyaan'])
        assistant = _answer_block(r['target_text'], r.get('sumber_url'))
        samples.append(_sample(
            [{'role': 'system', 'content': SYSTEM_PROMPT},
             {'role': 'user', 'content': user},
             {'role': 'assistant', 'content': assistant}],
            {'id': r.get('id') or r['pertanyaan'][:40],
             'question': r['pertanyaan'],
             'answer': assistant,
             'refusal': False,
             'category': r.get('kategori'),
             'source': r.get('_sumber'),
             'grounding': round(grounding, 2),
             'kunci_fakta': r.get('kunci_fakta') or '',
             'url': r.get('sumber_url')}))
        konteks_per_sampel.append(ctx)

    # Sampel negatif: konteks milik pertanyaan lain, jawaban harus ditolak.
    # Konteks diambil dari daftar sampel (bukan indeks baris QA), supaya
    # urutannya selalu sama dengan sampel yang dihasilkan.
    positif = list(samples)
    n_neg = int(round(len(positif) * refusal_ratio / (1 - refusal_ratio)))
    n_neg = min(n_neg, len(positif))
    dipakai = 0
    for i in range(n_neg * 3):
        if dipakai >= n_neg:
            break
        a = positif[(i * 7) % len(positif)]
        j = (i * 7 + 13) % len(positif)
        b = positif[j]
        url_a = konteks_per_sampel[(i * 7) % len(positif)][0].get('url', '')
        url_b = konteks_per_sampel[j][0].get('url', '')
        if not url_b or url_a == url_b:
            continue
        konteks = format_context(([core] if core else []) +
                                 konteks_per_sampel[j][:top_k_context])
        user = 'Konteks Dokumen:\n%s\n\nPertanyaan: %s' % (konteks, a['question'])
        samples.append(_sample(
            [{'role': 'system', 'content': SYSTEM_PROMPT},
             {'role': 'user', 'content': user},
             {'role': 'assistant', 'content': REFUSAL_ANSWER}],
            {'id': 'neg_%03d' % dipakai,
             'question': a['question'],
             'answer': REFUSAL_ANSWER,
             'refusal': True,
             'category': a.get('category'),
             'source': 'negatif',
             'grounding': 0.0,
             'url': url_b}))
        dipakai += 1

    rng.shuffle(samples)
    n_train = int(len(samples) * train_ratio)
    train, ev = samples[:n_train], samples[n_train:]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (('train_qa', train), ('eval_qa', ev), ('all_qa', samples)):
        with open(out_dir / (name + '.jsonl'), 'w', encoding='utf-8') as f:
            for s in data:
                f.write(json.dumps(s, ensure_ascii=False) + '\n')

    laporan['total'] = len(samples)
    laporan['train'] = len(train)
    laporan['eval'] = len(ev)
    laporan['positif'] = sum(1 for s in samples if not s['refusal'])
    laporan['negatif'] = sum(1 for s in samples if s['refusal'])
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'sft_dataset_report.json').write_text(
        json.dumps(laporan, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[sft] train=%d eval=%d (positif=%d negatif=%d) grounded=%d/%d anchored=%d'
          % (len(train), len(ev), laporan['positif'], laporan['negatif'],
             laporan['grounded'], len(rows), laporan['anchored']))
    print('[sft] sumber: kurasi %d/%d grounded, knowledge base %d/%d grounded'
          % (laporan['grounded_kurasi'], laporan['n_kurasi'],
             laporan['grounded_kb'], laporan['n_knowledge_base']))
    if laporan['ungrounded']:
        print('[sft] %d pasang belum ground penuh:' % len(laporan['ungrounded']))
        for u in laporan['ungrounded'][:5]:
            print('   ', u)
    return samples


def main():
    ap = argparse.ArgumentParser(description='Bangun dataset SFT ChatML untuk Qwen2.5')
    ap.add_argument('--qa', default=None, help='file QA terkurasi sumber')
    ap.add_argument('--kb', default=None,
                    help='file knowledge base jsonl (default: data/processed/qa_kb.jsonl)')
    ap.add_argument('--no-kb', dest='use_kb', action='store_false',
                    help='jangan pakai knowledge base')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--train-ratio', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--top-k-context', type=int, default=None)
    ap.add_argument('--refusal-ratio', type=float, default=None)
    ap.add_argument('--no-dense', action='store_true')
    args = ap.parse_args()
    build_dataset(qa_path=args.qa, out_dir=args.out_dir, train_ratio=args.train_ratio,
                  seed=args.seed, top_k_context=args.top_k_context,
                  refusal_ratio=args.refusal_ratio, use_dense=not args.no_dense,
                  kb_path=args.kb, use_kb=args.use_kb)


if __name__ == '__main__':
    main()
