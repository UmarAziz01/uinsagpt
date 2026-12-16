"""Metrik evaluasi UINSAGPT v3 (generation, guardrail, dan kualitas gabungan.

Modul ini murni fungsi hitung-menghitung tanpa dependensi berat, sehingga bisa
dipakai dari tiga tempat tanpa duplikasi:

* ``scripts/run_evaluation.py``  -- evaluasi retrieval + generation penuh
* ``scripts/run_uas.py``         -- simulasi 60 soal UAS
* ``src/training.py``            -- callback saat training (early stopping,
  pemilihan model terbaik, dan K-fold hyperparameter search)
"""

import re

from .prompt_template import is_refusal

STOPWORDS = {
    'yang', 'dan', 'di', 'dari', 'untuk', 'pada', 'dengan', 'itu', 'ini',
    'atau', 'adalah', 'dalam', 'sebagai', 'oleh', 'akan', 'tidak', 'juga',
    'bagi', 'agar', 'sudah', 'telah', 'lebih', 'ke', 'di', 'pun', 'saja',
    'bisa', 'buat', 'pada', 'yaitu', 'karena', 'kata', 'dalam',
}


def _norm(text):
    """Normalisasi teks: huruf kecil, spasi rapat."""
    return ' '.join(str(text or '').lower().split())


def _words(text):
    """Token kata bermakna (buang stopword dan token pendek)."""
    return [w for w in re.findall(r'[a-z0-9]+', _norm(text))
            if w not in STOPWORDS and len(w) > 2]


def token_f1(reference, prediction) -> float:
    """F1 unigram jawaban rujukan vs jawaban model (tanpa stopword).

    ROUGE-L butuh paket rouge-score; metrik ini selalu tersedia sehingga
    bisa dipakai sebagai cadangan saat evaluating di Colab.
    """
    ref, pred = _words(reference), _words(prediction)
    if not ref or not pred:
        return 1.0 if (not ref and not pred) else 0.0
    ref_set, pred_set = set(ref), set(pred)
    inter = len(ref_set & pred_set)
    if inter == 0:
        return 0.0
    prec = inter / len(pred_set)
    rec = inter / len(ref_set)
    return 2 * prec * rec / (prec + rec)


def rouge_l(reference, prediction) -> float:
    """ROUGE-L F-measure. Pakai rouge-score bila tersedia."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        return scorer.score(str(reference or ''), str(prediction or ''))['rougeL'].fmeasure
    except Exception:
        return token_f1(reference, prediction)


def key_fact_accuracy(kunci_fakta, answer):
    """Fraksi kunci fakta yang muncul di jawaban model.

    Kunci fakta dipisah tanda titik koma. Sebuah fakta dianggap muncul bila
    minimal 80% kata berarta (>2 huruf) dari fakta itu ada di jawaban.
    ``None`` bila kunci faktanya kosong (tidak bisa dinilai).
    """
    facts = [f.strip() for f in str(kunci_fakta or '').split(';') if f.strip()]
    if not facts:
        return None
    low = _norm(answer)
    ok = 0
    for fact in facts:
        words = [w for w in fact.lower().split() if len(w) > 2]
        if not words:
            continue
        if sum(1 for w in words if w in low) / len(words) >= 0.8:
            ok += 1
    return ok / len(facts)


def _mean(values):
    vals = [v for v in values if v is not None]
    return float(sum(vals) / len(vals)) if vals else 0.0


def summarize_generation(items):
    """Ringkasan metrik generation dari daftar hasil per soal.

    ``items`` berisi dict dengan kunci:

    * ``reference``      -- jawaban acuan
    * ``prediction``     -- jawaban model
    * ``kunci_fakta``    -- kunci fakta (boleh None)
    * ``expect_refusal`` -- True bila soal ini seharusnya ditolak

    Metrik yang dihitung: ROUGE-L, token-F1, key-fact accuracy, tingkat
    penolakan, presisi penolakan (dari jawaban yang menolak, berapa yang
    memang seharusnya ditolak), dan recall penolakan (dari soal negatif,
    berapa yang benar-benar ditolak).
    """
    rouge, tf1, kf = [], [], []
    n = len(items)
    refusals = 0
    tp = fp = fn = 0

    for it in items:
        ref = it.get('reference') or ''
        pred = it.get('prediction') or ''
        rouge.append(rouge_l(ref, pred))
        tf1.append(token_f1(ref, pred))
        k = key_fact_accuracy(it.get('kunci_fakta'), pred)
        if k is not None:
            kf.append(k)
        refused = is_refusal(pred)
        refusals += 1 if refused else 0
        if it.get('expect_refusal'):
            if refused:
                tp += 1
            else:
                fn += 1
        elif refused:
            fp += 1

    n_ref = tp + fn
    return {
        'n': n,
        'rougeL': round(_mean(rouge), 4),
        'token_f1': round(_mean(tf1), 4),
        'key_fact_accuracy': round(_mean(kf), 4),
        'refusal_rate': round(refusals / n, 4) if n else 0.0,
        'refusal_precision': round(tp / (tp + fp), 4) if (tp + fp) else None,
        'refusal_recall': round(tp / n_ref, 4) if n_ref else None,
        'n_refusal_expected': n_ref,
    }


def quality_score(report):
    """Skor kualitas gabungan dari ringkasan metrik generation.

    Dipakai sebagai objektif K-fold search dan sebagai metrik yang dipantau
    early stopping. Bobot: key-fact 0,5 (fakta paling penting), ROUGE-L 0,3
    (kecocokan kalimat), recall penolakan 0,2 (guardrail). Komponen yang tidak
    tersedia (None) dilewati dan bobotnya dinormalisasi ulang.
    """
    if not report:
        return 0.0
    komponen = [
        (0.5, report.get('key_fact_accuracy')),
        (0.3, report.get('rougeL')),
        (0.2, report.get('refusal_recall')),
    ]
    ada = [(b, v) for b, v in komponen if v is not None]
    if not ada:
        return 0.0
    total_bobot = sum(b for b, _ in ada)
    return round(sum(b * float(v) for b, v in ada) / total_bobot, 4)


def perplexity(loss):
    """Perplexity dari nilai loss (mean negative log-likelihood)."""
    try:
        import math

        return round(math.exp(float(loss)), 4)
    except Exception:
        return None
