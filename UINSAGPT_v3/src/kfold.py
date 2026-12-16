"""K-fold hyperparameter search untuk fine-tuning QLoRA UINSAGPT v3.

Ide: dataset SFT yang ada kecil (312 pasang, ~265 untuk latih). Satu kali
training dengan hyperparameter tebakan tidak memberi tanda tangan apakah
learning rate atau rank LoRA-nya benar. K-fold membagi data menjadi beberapa
lipatan, setiap konfigurasi dilatih pada lipatan latih dan dinilai pada
lipatan validasi, lalu semua skornya dirata-ratakan.

Yang dioptimasi:

* ``quality_score`` -- gabungan key-fact accuracy, ROUGE-L, dan recall
  penolakan (guardrail). Lebih dekat ke "kualitas model" yang dilihat user.
* ``eval_loss`` -- loss validasi (perplexity), ataukoma kombinasi keduanya.

Setiap lipatan memakai early stopping dan menyimpan adapter terbaik; adapter
dari percobaan terbaik disalin ke folder ``best_adapter``.
"""

import gc
import json
import random
import time
from pathlib import Path

from . import config as C
from .training import (EarlyStopSaveBestCallback, EvalQualityCallback,
                       attach_kunci_fakta, build_lora_config,
                       build_sft_trainer, load_base_model, load_sft_rows,
                       make_folds, reset_lora_weights)

DEFAULT_SPACE = {
    'learning_rate': [1e-4, 2e-4, 3e-4],
    'lora_r': [8, 16, 32],
    'lora_alpha': [16, 32, 64],
    'lora_dropout': [0.05, 0.1],
    'num_train_epochs': [2, 3, 4],
    'warmup_ratio': [0.0, 0.05, 0.1],
    'weight_decay': [0.0, 0.01],
    'lr_scheduler_type': ['cosine', 'linear'],
}

# Nilai tetap (tidak dioptimasi) supaya perbandingan antar percobaan adil.
FIXED = {
    'batch_size': 2,
    'eval_batch_size': 2,
    'grad_accum': 4,
    'max_seq': 2048,
}


def sample_configs(space, n_trials, seed=42):
    """Acak ``n_trials`` kombinasi dari ruang pencarian."""
    rng = random.Random(seed)
    keys = list(space)
    combos = []
    for _ in range(max(1, n_trials)):
        combos.append({k: rng.choice(space[k]) for k in keys})
    # buang duplikat
    uniq, seen = [], set()
    for c in combos:
        key = json.dumps(c, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


class LoraModelPool:
    """Kelola model dasar + adapter LoRA yang dipakai ulang antar lipatan.

    Model dasar 4-bit hanya dimuat satu kali; tiap lipatan cukup
    menginisialisasi ulang bobot adapter, sehingga K-fold jauh lebih murah
    daripada memuat ulang model tiap kali.
    """

    def __init__(self, base_model=None, tokenizer=None, device=None, base_model_name=None):
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.device = device or C.device()
        self.base_model_name = base_model_name
        self.peft_model = None
        self.current_params = None

    def _load_base(self):
        if self.base_model is None:
            self.base_model, self.tokenizer = load_base_model(
                base_model=self.base_model_name, device=self.device, load_4bit=True)
            try:
                from peft import prepare_model_for_kbit_training

                self.base_model = prepare_model_for_kbit_training(self.base_model)
            except Exception as e:
                print('[kfold] prepare_model_for_kbit_training dilewati:', e)
        return self.base_model

    def acquire(self, lora_params):
        """Kembalikan PeftModel dengan bobot LoRA baru untuk konfigurasi ini."""
        from peft import get_peft_model

        if self.peft_model is not None:
            if self.current_params == lora_params:
                if reset_lora_weights(self.peft_model):
                    return self.peft_model
            try:
                self.base_model = self.peft_model.unload()
            except Exception as e:
                print('[kfold] unload adapter gagal (%s), muat ulang model dasar' % e)
                self.base_model = None
            self.peft_model = None

        base = self._load_base()
        cfg = build_lora_config(r=lora_params['lora_r'],
                                alpha=lora_params['lora_alpha'],
                                dropout=lora_params['lora_dropout'])
        self.peft_model = get_peft_model(base, cfg)
        self.current_params = lora_params
        return self.peft_model


def _pick_best(records, metric, mode='max'):
    """Ambil catatan evaluasi terbaik menurut metrik tertentu."""
    valid = [r for r in records if r.get(metric) is not None]
    if not valid:
        return {}
    if mode == 'max':
        return max(valid, key=lambda r: float(r[metric]))
    return min(valid, key=lambda r: float(r[metric]))


def _fold_score(record, objective):
    """Skor satu lipatan sesuai objektif yang dipilih."""
    if objective == 'val_loss':
        return float(record.get('eval_loss') or 0.0)
    if objective == 'composite':
        q = float(record.get('quality_score') or 0.0)
        loss = float(record.get('eval_loss') or 0.0)
        return q - 0.1 * loss
    return float(record.get('quality_score') or 0.0)


def run_kfold_search(space=None, n_trials=8, n_splits=5, seed=42, objective='quality',
                     epochs=None, batch_size=None, grad_accum=None, max_seq=None,
                     gen_samples=12, patience=2, device=None, out_dir=None,
                     max_new_tokens=160, num_beams=1, teacher_forcing=True,
                     rows=None, time_budget_min=None, verbose=True):
    """Jalankan K-fold search dan kembalikan hasil + konfigurasi terbaik."""
    import torch

    space = dict(DEFAULT_SPACE if space is None else space)
    if epochs is not None:
        space['num_train_epochs'] = [epochs]
    rows = load_sft_rows() if rows is None else rows
    attach_kunci_fakta(rows)
    folds = make_folds(rows, n_splits=n_splits, seed=seed)
    fixed = dict(FIXED)
    if batch_size:
        fixed['batch_size'] = batch_size
    if grad_accum:
        fixed['grad_accum'] = grad_accum
    if max_seq:
        fixed['max_seq'] = max_seq

    monitor, mode = ('eval_loss', 'min') if objective == 'val_loss' else \
        ('quality_score', 'max')
    out_dir = Path(out_dir or (C.RESULTS / 'hparam_search' /
                                time.strftime('%Y%m%d_%H%M%S')))
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = sample_configs(space, n_trials, seed=seed)
    pool = LoraModelPool(device=device)
    trials, fold_rows = [], []
    best = {'score': None, 'config': None, 'fold': None, 'dir': None}
    started = time.time()

    for t_idx, config in enumerate(configs):
        if time_budget_min and (time.time() - started) / 60 > time_budget_min:
            print('[kfold] batas waktu habis, percobaan dihentikan')
            break
        lora_params = {k: config[k] for k in ('lora_r', 'lora_alpha', 'lora_dropout')}
        print('\n[kfold] percobaan %d/%d: %s' % (t_idx + 1, len(configs), config))
        try:
            peft_model = pool.acquire(lora_params)
        except Exception as e:
            print('[kfold] gagal menyiapkan adapter:', e)
            continue

        scores, losses, quals = [], [], []
        for k, (tr_idx, va_idx) in enumerate(folds):
            train_rows = [rows[i] for i in tr_idx]
            val_rows = [rows[i] for i in va_idx]
            fold_dir = out_dir / ('trial%02d_fold%d' % (t_idx, k))
            fold_dir.mkdir(parents=True, exist_ok=True)

            trainer = build_sft_trainer(
                peft_model, pool.tokenizer, train_rows, val_rows,
                out_dir=fold_dir / 'checkpoint', peft_config=None,
                epochs=config['num_train_epochs'], lr=config['learning_rate'],
                batch_size=fixed['batch_size'],
                eval_batch_size=fixed['eval_batch_size'],
                grad_accum=fixed['grad_accum'], max_seq=fixed['max_seq'],
                warmup_ratio=config['warmup_ratio'],
                weight_decay=config['weight_decay'],
                scheduler=config['lr_scheduler_type'], seed=seed,
                save_strategy='epoch', save_total_limit=1)

            quality_cb = EvalQualityCallback(
                rows=val_rows, tokenizer=pool.tokenizer, gen_samples=gen_samples,
                max_new_tokens=max_new_tokens, num_beams=num_beams,
                gen_eval=True, teacher_forcing=teacher_forcing, verbose=verbose)
            stop_cb = EarlyStopSaveBestCallback(
                metric=monitor, mode=mode, patience=patience,
                save_dir=fold_dir / 'best', verbose=verbose)
            trainer.add_callback(quality_cb)
            trainer.add_callback(stop_cb)
            # Callback butuh reference trainer untuk menyimpan adapter terbaik.
            quality_cb.trainer = trainer
            stop_cb.trainer = trainer

            trainer.train()
            record = _pick_best(quality_cb.records, monitor, mode)
            score = _fold_score(record, objective)
            scores.append(score)
            losses.append(float(record.get('eval_loss') or 0.0))
            quals.append(float(record.get('quality_score') or 0.0))
            fold_rows.append({
                'trial': t_idx, 'fold': k, 'score': round(score, 4),
                'eval_loss': round(float(record.get('eval_loss') or 0.0), 4),
                'quality_score': round(float(record.get('quality_score') or 0.0), 4),
                'rougeL': record.get('rougeL'),
                'key_fact_accuracy': record.get('key_fact_accuracy'),
                'refusal_recall': record.get('refusal_recall'),
                'token_accuracy': record.get('token_accuracy'),
                'epoch': record.get('epoch'),
                **config,
            })
            print('[kfold] trial %d fold %d -> skor %.4f (loss %.4f, kualitas %.4f)'
                  % (t_idx, k, score, losses[-1], quals[-1]))

            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not scores:
            continue
        mean_score = sum(scores) / len(scores)
        trials.append({
            'trial': t_idx, 'score': round(mean_score, 4),
            'mean_eval_loss': round(sum(losses) / len(losses), 4),
            'mean_quality': round(sum(quals) / len(quals), 4),
            'folds': len(scores), **config,
        })
        better = best['score'] is None or (
            mean_score > best['score'] if mode == 'max' else mean_score < best['score'])
        if better:
            best = {'score': mean_score, 'config': dict(config), 'fold': t_idx,
                    'dir': str(out_dir)}
            # adapter terbaik lipatan terbaik pada percobaan ini
            cand = out_dir / ('trial%02d_fold%d' % (t_idx,
                                                     scores.index(max(scores))
                                                     if mode == 'max'
                                                     else scores.index(min(scores))))
            src = cand / 'best'
            if src.exists():
                from .training import copy_dir

                copy_dir(src, out_dir / 'best_adapter')
        _dump(out_dir, trials, fold_rows, best, objective, space, fixed)

    _dump(out_dir, trials, fold_rows, best, objective, space, fixed)
    return {'trials': trials, 'folds': fold_rows, 'best': best, 'out_dir': str(out_dir),
            'objective': objective}


def _dump(out_dir, trials, fold_rows, best, objective, space, fixed):
    """Tulis hasil tengah ke disk (aman kalau proses terputus)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'trials.json').write_text(
        json.dumps(trials, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'folds.json').write_text(
        json.dumps(fold_rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'best_config.json').write_text(json.dumps({
        'objective': objective, 'search_space': space, 'fixed': fixed,
        'best_score': best.get('score'), 'best_config': best.get('config'),
        'best_trial': best.get('fold'),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    _csv(out_dir / 'trials.csv', trials)
    _csv(out_dir / 'folds.csv', fold_rows)


def _csv(path, rows):
    import csv

    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_summary(result):
    """Cetak tabel ringkas hasil search."""
    trials = result.get('trials') or []
    if not trials:
        print('[kfold] tidak ada percobaan yang selesai')
        return
    best = result.get('best') or {}
    print('\n== Hasil K-fold search (objektif: %s) ==' % result.get('objective'))
    header = ['trial', 'score', 'mean_eval_loss', 'mean_quality'] + \
        [k for k in DEFAULT_SPACE if k in trials[0]]
    print(' | '.join(header))
    for t in sorted(trials, key=lambda r: r['score'],
                    reverse=result.get('objective') != 'val_loss'):
        print(' | '.join(str(t.get(k)) for k in header))
    print('\nKonfigurasi terbaik: %s' % json.dumps(best.get('config'),
                                                    ensure_ascii=False))
    print('Skor terbaik: %s' % best.get('score'))
    print('Adapter terbaik: %s' % (Path(result['out_dir']) / 'best_adapter'))
