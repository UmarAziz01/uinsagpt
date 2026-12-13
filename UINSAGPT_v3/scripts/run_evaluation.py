"""Evaluasi UINSAGPT v3: retrieval (Hit@k, MRR) dan generation (ROUGE-L, key fact).

Metrik retrieval membandingkan tiga metode: BM25 (leksikal), dense E5
(semantik), dan hybrid RRF. Metrik generation membandingkan jawaban model
dengan jawaban acuan pada set evaluasi.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

# Konsol Windows memakai cp1252; teks jawaban model bisa memuat karakter
# di luar cp1252 dan membuat print gagal. Paksa UTF-8.
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


from src import config as C  # noqa: E402
from src.prompt_template import format_context, is_refusal  # noqa: E402
from src.retriever import HybridRetriever, load_chunks  # noqa: E402

BATCH = 64


def _rrf_orders(bm25_scores, dense_scores, k):
    """Urutan indeks chunk per metode (1-based rank)."""
    out = {}
    order = np.argsort(-bm25_scores)[:k]
    out['bm25'] = order
    fused = np.zeros(len(bm25_scores), dtype=np.float32)
    for r, idx in enumerate(order, start=1):
        fused[idx] += 1.0 / (C.RRF_K + r)
    if dense_scores is not None:
        order = np.argsort(-dense_scores)[:k]
        out['dense'] = order
        for r, idx in enumerate(order, start=1):
            fused[idx] += 1.0 / (C.RRF_K + r)
    out['hybrid'] = np.argsort(-fused)[:k]
    return out


def evaluate_retrieval(retriever, rows, ks=(1, 3, 5), top_k=None):
    """Hit@k dan MRR untuk BM25, dense, dan hybrid."""
    top_k = max(max(ks), C.TOP_K_RETRIEVE) if top_k is None else top_k
    gold_urls = [r.get('sumber_url') or '' for r in rows]

    hits = {m: {k: 0 for k in ks} for m in ('bm25', 'dense', 'hybrid')}
    mrr = {m: 0.0 for m in ('bm25', 'dense', 'hybrid')}
    ada_dense = False
    detail = []

    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        questions = [r['pertanyaan'] for r in batch]
        bm25_scores = retriever.bm25.get_scores_batch(questions)
        dense_scores = None
        if retriever.E is not None:
            ada_dense = True
            if retriever.encoder is None:
                from src.retriever import DenseEncoder

                retriever.encoder = DenseEncoder()
            qe = retriever.encoder.encode_queries(questions)
            dense_scores = (qe @ retriever.E.T).astype(np.float32)

        for i, row in enumerate(batch):
            gold = gold_urls[start + i]
            b = bm25_scores[i]
            d = dense_scores[i] if dense_scores is not None else None
            orders = _rrf_orders(b, d, top_k)
            ranks = {}
            for method, order in orders.items():
                if method == 'dense' and not ada_dense:
                    ranks[method] = None
                    continue
                r_pos = None
                for rank, idx in enumerate(order, start=1):
                    if retriever.chunks[idx].get('url') == gold:
                        r_pos = rank
                        break
                ranks[method] = r_pos
                if r_pos:
                    mrr[method] += 1.0 / r_pos
                    for k in ks:
                        if r_pos <= k:
                            hits[method][k] += 1
            detail.append({'id': row.get('id') or row['pertanyaan'][:40],
                           'pertanyaan': row['pertanyaan'],
                           'gold_url': gold,
                           'rank_bm25': ranks['bm25'],
                           'rank_dense': ranks.get('dense'),
                           'rank_hybrid': ranks['hybrid']})

    n = max(len(rows), 1)
    report = {}
    for method in hits:
        if method == 'dense' and not ada_dense:
            continue
        report[method] = {('hit@%d' % k): round(hits[method][k] / n, 4) for k in ks}
        report[method]['mrr'] = round(mrr[method] / n, 4)
    return report, detail


def _rouge_l(reference, prediction):
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        return scorer.score(reference, prediction)['rougeL'].fmeasure
    except Exception:
        ref = set(str(reference).lower().split())
        pred = set(str(prediction).lower().split())
        if not ref:
            return 0.0
        inter = len(ref & pred)
        return 0.0 if not inter else 2 * inter / (len(ref) + len(pred))


def _key_fact_accuracy(kunci_fakta, answer):
    facts = [f.strip() for f in str(kunci_fakta or '').split(';') if f.strip()]
    if not facts:
        return None
    low = str(answer).lower()
    ok = 0
    for fact in facts:
        words = [w for w in fact.lower().split() if len(w) > 2]
        if not words:
            continue
        if sum(1 for w in words if w in low) / len(words) >= 0.8:
            ok += 1
    return ok / len(facts)


def evaluate_generation(retriever, rows, generator=None, top_k=None, batch_size=4,
                        num_beams=4, max_new_tokens=None):
    """ROUGE-L, key-fact accuracy, dan tingkat penolakan jawaban model."""
    top_k = C.TOP_K_CONTEXT if top_k is None else top_k
    from src.generator import format_answer

    detail = []
    rouge_all, kf_all, refusals = [], [], 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        questions = [r['pertanyaan'] for r in batch]
        hits = retriever.search_batch(questions, k=top_k)
        ctxs = [[h['chunk'] for h in hs[:top_k]] for hs in hits]
        if generator is not None:
            answers = generator.generate_batch(questions, ctxs, batch_size=batch_size,
                                               num_beams=num_beams,
                                               max_new_tokens=max_new_tokens)
        else:
            # Tanpa model: jawaban baseline ekstraktif dari potongan konteks.
            answers = [' '.join(c['text'] for c in cs)[:600] for cs in ctxs]
        for row, ans, cx in zip(batch, answers, ctxs):
            ans = format_answer(ans, cx)
            ref = row.get('target_text') or ''
            r = _rouge_l(ref, ans)
            kf = _key_fact_accuracy(row.get('kunci_fakta'), ans)
            ref_flag = is_refusal(ans)
            refusals += 1 if ref_flag else 0
            rouge_all.append(r)
            if kf is not None:
                kf_all.append(kf)
            detail.append({'id': row.get('id') or row['pertanyaan'][:40],
                           'pertanyaan': row['pertanyaan'],
                           'jawaban': ans,
                           'referensi': ref,
                           'rougeL': round(r, 4),
                           'key_fact': None if kf is None else round(kf, 3),
                           'refusal': ref_flag})

    n = max(len(rouge_all), 1)
    report = {
        'rougeL': round(float(np.mean(rouge_all)) if rouge_all else 0.0, 4),
        'key_fact_accuracy': round(float(np.mean(kf_all)) if kf_all else 0.0, 4),
        'refusal_rate': round(refusals / n, 4),
        'n': len(rouge_all),
    }
    return report, detail


def run_evaluation(qa_file=None, limit=None, run_generation=False, top_k=None,
                   device=None, use_dense=True, out_dir=None, build_dense=False,
                   model=None, load_4bit=False, batch_size=4, num_beams=4,
                   max_new_tokens=None):
    """Jalankan evaluasi penuh dan simpan laporan."""
    qa_file = Path(qa_file or C.QA_ALL)
    rows = [json.loads(l) for l in open(qa_file, encoding='utf-8') if l.strip()]
    if limit:
        rows = rows[:limit]

    chunks = load_chunks()
    retriever = HybridRetriever(chunks=chunks, use_dense=use_dense, device=device,
                                 build_dense=build_dense)
    report, detail = evaluate_retrieval(retriever, rows, top_k=top_k)

    if run_generation:
        generator = None
        if use_dense:
            from src.generator import Generator

            generator = Generator(device=device, base_model=model,
                                  load_4bit=load_4bit)
        gen_report, gen_detail = evaluate_generation(retriever, rows, generator=generator,
                                                     top_k=top_k, batch_size=batch_size,
                                                     num_beams=num_beams,
                                                     max_new_tokens=max_new_tokens)
        report['generation'] = gen_report
        detail = [{**d, **g} for d, g in zip(detail, gen_detail)]

    report['n_pertanyaan'] = len(rows)
    report['n_chunk'] = len(chunks)
    out_dir = Path(out_dir or C.RESULTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'evaluation_report.json').write_text(
        json.dumps({'report': report, 'detail': detail}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return {'report': report, 'detail': detail}


def main():
    ap = argparse.ArgumentParser(description='Evaluasi retrieval + generation UINSAGPT v3')
    ap.add_argument('--qa', default=None, help='file QA jsonl')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--generation', action='store_true',
                    help='sekaligus hitung metrik jawaban (butuh model)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--no-dense', action='store_true')
    ap.add_argument('--build-dense', action='store_true',
                    help='hitung embedding dense bila indeksnya belum ada')
    ap.add_argument('--model', default=None,
                    help='model dasar untuk metrik generation (default dari config)')
    ap.add_argument('--4bit', dest='load_4bit', action='store_true',
                    help='muat model dasar terkuantisasi 4-bit (hemat VRAM)')
    ap.add_argument('--batch-size', type=int, default=4,
                    help='jumlah pertanyaan sekaligus saat generate')
    ap.add_argument('--num-beams', type=int, default=4,
                    help='beam search; 1 = greedy (paling hemat VRAM)')
    ap.add_argument('--max-new-tokens', type=int, default=None,
                    help='batas token jawaban (default 320)')
    args = ap.parse_args()
    run_evaluation(qa_file=args.qa, limit=args.limit, run_generation=args.generation,
                   device=args.device, use_dense=not args.no_dense,
                   build_dense=args.build_dense, model=args.model,
                   load_4bit=args.load_4bit, batch_size=args.batch_size,
                   num_beams=args.num_beams, max_new_tokens=args.max_new_tokens)


if __name__ == '__main__':
    main()
