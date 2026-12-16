"""Utilitas training UINSAGPT v3: metrik, early stopping, dan K-fold search.

Modul ini membungkus bagian yang selama ini tersebar di notebook:

* ``build_sft_trainer``  -- pabrik ``SFTTrainer`` yang aman terhadap
  perbedaan versi TRL/transformers (nama argumen berubah antar versi).
* ``EvalQualityCallback`` -- menghitung metrik kualitas model **selama**
  training: eval loss, perplexity, akurasi token (teacher forcing), dan
  metrik generation (ROUGE-L, key-fact, guardrail penolakan).
* ``EarlyStopSaveBestCallback`` -- menghentikan training saat metrik tidak
  membaik lagi, sambil **menyimpan adapter model terbaik**.
* ``make_folds`` / ``reset_lora_weights`` -- pendukung K-fold hyperparameter
  search tanpa memuat ulang model dasar tiap fold.
"""

import inspect
import json
import math
import random
import shutil
from pathlib import Path

from . import config as C
from .metrics import perplexity, quality_score, summarize_generation

try:  # TrainerCallback ada di transformers >= 4.6
    from transformers import TrainerCallback
except Exception:  # pragma: no cover - fallback supaya impor tidak gagal
    class TrainerCallback:  # type: ignore
        def on_init_end(self, args, state, control, **kwargs):
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            return control


# --------------------------------------------------------------- dataset ----

def load_sft_rows(path=None):
    """Baca dataset SFT (jsonl) menjadi list of dict."""
    path = Path(path or C.SFT_ALL)
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def kunci_fakta_lookup(qa_path=None):
    """Peta (pertanyaan, url) -> kunci fakta, dari dataset QA warisan.

    Dataset SFT tidak menyimpan kunci fakta, sehingga diambil dari
    ``data/processed/qa_all.jsonl`` yang sama dengan sumber pembangunnya.
    """
    path = Path(qa_path or C.QA_ALL)
    table = {}
    if not path.exists():
        return table
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r.get('pertanyaan'), r.get('sumber_url'))
            if r.get('kunci_fakta'):
                table[key] = r['kunci_fakta']
    return table


def attach_kunci_fakta(rows, table=None):
    """Tempel kunci fakta ke baris dataset SFT (tidak mengubah messages)."""
    table = kunci_fakta_lookup() if table is None else table
    for r in rows:
        if not r.get('kunci_fakta'):
            r['kunci_fakta'] = table.get((r.get('question'), r.get('url')))
    return rows


def sample_eval_rows(rows, n=16, seed=42):
    """Cuplikan baris eval yang seimbang antara soal positif dan negatif.

    Balanced sampling penting: tanpa penolakan, metrik guardrail tidak pernah
    terukur dan model bisa saja "menjawab semua" tanpa penalty.
    """
    rng = random.Random(seed)
    pos = [r for r in rows if not r.get('refusal')]
    neg = [r for r in rows if r.get('refusal')]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_neg = min(len(neg), max(1, n // 4))
    n_pos = min(len(pos), n - n_neg)
    chosen = pos[:n_pos] + neg[:n_neg]
    rng.shuffle(chosen)
    return chosen


# ----------------------------------------------------------------- model ----

def build_lora_config(r=16, alpha=32, dropout=0.05, target_modules=None):
    """LoRAConfig standar proyek (target module tetap agar bisa dibandingkan)."""
    from peft import LoraConfig

    target_modules = target_modules or [
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
    ]
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias='none',
                      task_type='CAUSAL_LM', target_modules=list(target_modules))


def load_base_model(base_model=None, device=None, load_4bit=True, dtype=None):
    """Muat model dasar terkuantisasi 4-bit (QLoRA) atau penuh."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_model = base_model or C.BASE_MODEL
    device = device or C.device()
    if device != 'cuda':
        load_4bit = False

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'   # saat training

    kwargs = {'device_map': 'auto' if device == 'cuda' else None}
    major = 0
    try:
        import transformers

        major = int(str(transformers.__version__).split('.')[0])
    except Exception:
        pass
    dtype_key = 'dtype' if major >= 5 else 'torch_dtype'

    compute_dtype = dtype
    if compute_dtype is None:
        cap = torch.cuda.get_device_capability() if device == 'cuda' else (0, 0)
        compute_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16

    if load_4bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True)
    kwargs[dtype_key] = compute_dtype

    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    model.config.use_cache = False
    return model, tokenizer


def reset_lora_weights(model):
    """Acak ulang bobot adapter LoRA supaya fold berikutnya mulai dari awal.

    Dipakai K-fold search: model dasar (kuantisasi 4-bit) tetap di VRAM, jadi
    tidak perlu memuat ulang basis model tiap fold.
    """
    reset = 0
    for module in model.modules():
        fn = getattr(module, 'reset_lora_parameters', None)
        if callable(fn):
            try:
                fn()
                reset += 1
            except Exception:
                pass
    return reset


# ------------------------------------------------------------- evaluation ----

def _device_of(model, device=None):
    """Device model; fallback ke CUDA bila tersedia."""
    if device is not None:
        return device
    dev = getattr(model, 'device', None)
    if dev is not None:
        return dev
    import torch

    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _messages_of(row):
    msgs = row.get('messages') or []
    return [m for m in msgs if m.get('role') in ('system', 'user')]


def generate_answers(model, tokenizer, rows, max_new_tokens=160, num_beams=1,
                     batch_size=1, device=None):
    """Hasilkan jawaban model untuk baris dataset SFT memakai format ChatML.

    Prompt disusun ulang dari messages system+user, persis seperti saat
    training dan inferensi, sehingga metrik mencerminkan perilaku nyata.
    """
    import torch

    if not rows:
        return []
    device = _device_of(model, device)
    prompts = [
        tokenizer.apply_chat_template(_messages_of(r), tokenize=False,
                                      add_generation_prompt=True)
        for r in rows
    ]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = 'left'   # decoder-only: padding kiri
    was_training = model.training
    prev_cache = getattr(model.config, 'use_cache', False)
    model.eval()
    model.config.use_cache = True

    answers = []
    try:
        with torch.inference_mode():
            for i in range(0, len(prompts), batch_size):
                batch = prompts[i:i + batch_size]
                enc = tokenizer(batch, return_tensors='pt', padding=True,
                                truncation=True,
                                max_length=C.MAX_PROMPT_TOKENS).to(device)
                gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id)
                if num_beams and num_beams > 1:
                    gen_kwargs.update(do_sample=False, num_beams=num_beams)
                else:
                    gen_kwargs.update(do_sample=False)
                out = model.generate(**enc, **gen_kwargs)
                prompt_len = enc['input_ids'].shape[-1]
                for r in range(len(batch)):
                    answers.append(tokenizer.decode(out[r][prompt_len:],
                                                    skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = prev_side
        model.config.use_cache = prev_cache
        if was_training:
            model.train()
    return answers


def teacher_forced_accuracy(model, tokenizer, rows, max_samples=64, device=None):
    """Akurasi token jawaban dengan teacher forcing + loss jawaban saja.

    Token prompt dimasker (-100), jadi hanya token jawaban yang dihitung.
    """
    import torch

    if not rows:
        return {'token_accuracy': None, 'answer_loss': None, 'n': 0}
    device = _device_of(model, device)
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    used = 0
    try:
        with torch.inference_mode():
            for row in rows[:max_samples]:
                msgs = row.get('messages') or []
                prompt_msgs = [m for m in msgs if m.get('role') != 'assistant']
                if not prompt_msgs or not any(m.get('role') == 'assistant' for m in msgs):
                    continue
                full = tokenizer.apply_chat_template(msgs, tokenize=False,
                                                    add_generation_prompt=False)
                prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False,
                                                       add_generation_prompt=True)
                n_prompt = len(tokenizer(prompt)['input_ids'])
                enc = tokenizer(full, return_tensors='pt')
                ids = enc['input_ids'].to(device)
                labels = ids.clone()
                labels[:, :n_prompt] = -100
                attn = torch.ones_like(ids)
                out = model(input_ids=ids, attention_mask=attn)
                logits = out.logits[:, :-1]
                labels = labels[:, 1:]
                mask = labels != -100
                if int(mask.sum()) == 0:
                    continue
                loss = torch.nn.functional.cross_entropy(
                    logits[mask].float(), labels[mask], reduction='sum')
                pred = logits.argmax(-1)
                correct += int((pred[mask] == labels[mask]).sum())
                total += int(mask.sum())
                loss_sum += float(loss)
                used += 1
    finally:
        if was_training:
            model.train()

    if not total:
        return {'token_accuracy': None, 'answer_loss': None, 'n': 0}
    return {
        'token_accuracy': round(correct / total, 4),
        'answer_loss': round(loss_sum / total, 4),
        'answer_perplexity': perplexity(loss_sum / total),
        'n': used,
    }


# -------------------------------------------------------------- callbacks ----

def _resolve_trainer(cb):
    """Trainer milik sebuah callback.

    `Trainer.add_callback` hanya mengisi atribut `model` pada callback, bukan
    `trainer`. Karena itu callback yang butuh `trainer.save_model` mencari
    reference-nya sendiri lebih dulu, lalu jatuh ke model langsung.
    """
    return getattr(cb, 'trainer', None)


def _resolve_model(cb):
    """Model yang dipakai callback: dari trainer bila ada, else atribut model."""
    trainer = _resolve_trainer(cb)
    if trainer is not None:
        return trainer.model
    return getattr(cb, 'model', None)


def _resolve_tokenizer(cb, trainer=None):
    """Tokenizer untuk callback: dari trainer bila ada, else atribut sendiri."""
    if trainer is None:
        trainer = _resolve_trainer(cb)
    if trainer is not None:
        tok = getattr(trainer, 'processing_class', None) or getattr(trainer, 'tokenizer', None)
        if tok is not None:
            return tok
    return getattr(cb, 'tokenizer', None)


class EvalQualityCallback(TrainerCallback):
    """Hitung metrik kualitas model setiap kali evaluasi berjalan.

    Yang dilaporkan:

    * ``eval_loss`` dan perplexity -- Loss dan perplexity dari dataset eval
    * ``token_accuracy`` -- akurasi prediksi token jawaban (teacher forcing)
    * ``answer_loss`` -- loss hanya pada token jawaban
    * ``rougeL``, ``key_fact_accuracy``, ``refusal_*`` -- metrik generation
      pada cuplikan eval (kalau ``gen_eval`` aktif)
    """

    def __init__(self, rows=None, tokenizer=None, gen_samples=16, max_new_tokens=160,
                 num_beams=1, gen_eval=True, teacher_forcing=True, max_teacher_samples=48,
                 seed=42, verbose=True):
        self.rows = rows or []
        self.tokenizer = tokenizer
        self.gen_samples = gen_samples
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.gen_eval = gen_eval and bool(rows)
        self.teacher_forcing = teacher_forcing
        self.max_teacher_samples = max_teacher_samples
        self.seed = seed
        self.verbose = verbose
        self.latest = {}
        self.records = []   # riwayat metrik tiap evaluasi (dipakai K-fold)

    def _subset(self):
        return sample_eval_rows(self.rows, self.gen_samples, seed=self.seed)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = metrics if metrics is not None else {}
        try:
            self._evaluate(args, state, control, metrics)
        except Exception as e:
            # Metrik hanya pelengkap. Kalau perhitungannya gagal, training
            # harus tetap jalan -- jangan sampai satu epoch panjang hilang
            # gara-gara error di callback.
            print('[eval] gagal menghitung metrik:', repr(e))
            self.records.append({k: v for k, v in metrics.items()})
        return control

    def _evaluate(self, args, state, control, metrics):
        model = _resolve_model(self)
        tokenizer = _resolve_tokenizer(self)
        if model is None:
            return control

        if 'eval_loss' in metrics:
            metrics['eval_perplexity'] = perplexity(metrics['eval_loss'])

        if self.teacher_forcing and tokenizer is not None:
            tf = teacher_forced_accuracy(model, tokenizer, self._subset(),
                                         max_samples=self.max_teacher_samples)
            metrics.update({k: v for k, v in tf.items() if v is not None})

        if self.gen_eval and tokenizer is not None:
            subset = self._subset()
            answers = generate_answers(model, tokenizer, subset,
                                       max_new_tokens=self.max_new_tokens,
                                       num_beams=self.num_beams)
            items = [{
                'reference': next((m['content'] for m in (r.get('messages') or [])
                                   if m.get('role') == 'assistant'), ''),
                'prediction': ans,
                'kunci_fakta': r.get('kunci_fakta'),
                'expect_refusal': bool(r.get('refusal')),
            } for r, ans in zip(subset, answers)]
            report = summarize_generation(items)
            metrics.update({
                'rougeL': report['rougeL'],
                'token_f1': report['token_f1'],
                'key_fact_accuracy': report['key_fact_accuracy'],
                'refusal_rate': report['refusal_rate'],
                'refusal_precision': report['refusal_precision'],
                'refusal_recall': report['refusal_recall'],
                'quality_score': quality_score(report),
            })
            self.latest['generation'] = report

        self.latest.update({k: v for k, v in metrics.items()})
        self.records.append({k: v for k, v in metrics.items()})
        if self.verbose:
            print('[eval] ' + json.dumps(
                {k: v for k, v in metrics.items() if k != 'epoch'},
                ensure_ascii=False, default=str))
        return control


class EarlyStopSaveBestCallback(TrainerCallback):
    """Early stopping yang menyimpan adapter model terbaik.

    Berbeda dari ``transformers.EarlyStoppingCallback``, callback ini juga
    menulis adapter LoRA terbaik ke folder sendiri, jadi model terbaik tetap
    ada walau training dihentikan lebih awal.
    """

    def __init__(self, metric='eval_loss', mode='min', patience=2, save_dir=None,
                 min_delta=0.0, verbose=True):
        self.metric = metric
        self.mode = mode
        self.patience = patience
        self.save_dir = Path(save_dir) if save_dir else None
        self.min_delta = min_delta
        self.verbose = verbose
        self.best = None
        self.best_step = None
        self.wait = 0
        self.history = []

    def _is_better(self, value):
        if self.best is None:
            return True
        if self.mode == 'max':
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def _save_best(self, state):
        if self.save_dir is None:
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        trainer = _resolve_trainer(self)
        try:
            if trainer is not None:
                trainer.save_model(str(self.save_dir))
            else:
                model = _resolve_model(self)
                if model is None:
                    raise RuntimeError('model tidak tersedia untuk disimpan')
                model.save_pretrained(str(self.save_dir))
        except Exception as e:
            print('[early-stop] gagal menyimpan adapter:', e)
            return
        tok = _resolve_tokenizer(self, trainer)
        if tok is not None:
            try:
                tok.save_pretrained(str(self.save_dir))
            except Exception:
                pass
        (self.save_dir / 'best_metrics.json').write_text(
            json.dumps({'metric': self.metric, 'mode': self.mode,
                        'value': self.best, 'step': self.best_step,
                        'epoch': getattr(state, 'epoch', None)},
                       ensure_ascii=False, indent=2), encoding='utf-8')

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = metrics if metrics is not None else {}
        value = metrics.get(self.metric)
        if value is None:
            return control
        value = float(value)
        improved = self._is_better(value)
        if improved:
            self.best = value
            self.best_step = getattr(state, 'global_step', None)
            self.wait = 0
            self._save_best(state)
            if self.verbose:
                print('[early-stop] metrik %s membaik -> %s (epoch %s), adapter disimpan'
                      % (self.metric, self.best, getattr(state, 'epoch', None)))
        else:
            self.wait += 1
            if self.verbose:
                print('[early-stop] metrik %s tidak membaik (%s), kesabaran %d/%d'
                      % (self.metric, value, self.wait, self.patience))
        self.history.append({'metric': self.metric, 'value': value, 'epoch':
                             getattr(state, 'epoch', None),
                             'improved': improved, 'best': self.best})
        if self.wait >= self.patience:
            control.should_training_stop = True
            if self.verbose:
                print('[early-stop] training dihentikan; model terbaik: %s = %s'
                      % (self.metric, self.best))
        return control


# ------------------------------------------------------- trainer factory ----

def _set_if_supported(cfg_params, kwargs, key, value):
    """Tambahkan argumen ke kwargs hanya kalau SFTConfig menerimanya.

    `inspect.signature(...).parameters` menghasilkan mappingproxy: bisa dibaca
    tapi tidak boleh ditulis. Yang ditulis harus dict kwargs.
    """
    if value is None:
        return
    if key in cfg_params:
        kwargs[key] = value


def build_sft_trainer(model, tokenizer, train_ds, eval_ds=None, out_dir=None,
                      peft_config=None, epochs=3, lr=2e-4, batch_size=2,
                      eval_batch_size=2, grad_accum=4, max_seq=2048,
                      warmup_ratio=0.0, weight_decay=0.0, scheduler='cosine',
                      seed=42, train_dtype=None, eval_strategy='epoch',
                      save_strategy='epoch', save_total_limit=2, packing=False,
                      **extra):
    """Bangun ``SFTTrainer`` dengan nama argumen yang aman antar versi."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if isinstance(train_ds, list):
        train_ds = Dataset.from_list([{'messages': r['messages']} for r in train_ds])
    if isinstance(eval_ds, list) and eval_ds:
        eval_ds = Dataset.from_list([{'messages': r['messages']} for r in eval_ds])

    cfg_params = inspect.signature(SFTConfig.__init__).parameters
    kwargs = dict(
        output_dir=str(out_dir or (C.MODELS / 'qwen25-3b-uinsa-lora')),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=scheduler,
        logging_steps=10,
        save_strategy=save_strategy,
        save_total_limit=save_total_limit,
        gradient_checkpointing=True,
        report_to=[],
        packing=packing,
        dataset_text_field='text',
        seed=seed,
    )
    if train_dtype:
        kwargs.update(train_dtype)
    # transformers >= 4.41 memakai eval_strategy; versi lama evaluation_strategy.
    # Jangan set keduanya karena sebagian versi menolak dua argumen sekaligus.
    if 'eval_strategy' in cfg_params:
        kwargs['eval_strategy'] = eval_strategy
    elif 'evaluation_strategy' in cfg_params:
        kwargs['evaluation_strategy'] = eval_strategy
    if 'max_seq_length' in cfg_params:
        kwargs['max_seq_length'] = max_seq
    elif 'max_length' in cfg_params:
        kwargs['max_length'] = max_seq
    _set_if_supported(cfg_params, kwargs, 'warmup_ratio', warmup_ratio)
    _set_if_supported(cfg_params, kwargs, 'weight_decay', weight_decay)
    kwargs.update(extra)

    # Hanya teruskan argumen yang didukung versi SFTConfig yang terpasang,
    # supaya tidak muncul TypeError "unexpected keyword argument".
    kwargs = {k: v for k, v in kwargs.items() if k in cfg_params}

    try:
        sft_config = SFTConfig(**kwargs)
    except TypeError:
        # Sebagian versi TRL menolak argumen tertentu walaupun namanya ada
        # di signature. Buang satu per satu sampai config berhasil dibuat.
        sft_config = None
        for k in list(kwargs):
            trial = {kk: vv for kk, vv in kwargs.items() if kk != k}
            try:
                sft_config = SFTConfig(**trial)
            except TypeError:
                continue
            print('[trainer] argumen tidak diterima, dibuang: %s' % k)
            kwargs = trial
            break
        if sft_config is None:
            raise

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = dict(model=model, args=sft_config, train_dataset=train_ds,
                          peft_config=peft_config)
    if eval_ds is not None:
        trainer_kwargs['eval_dataset'] = eval_ds
    if 'processing_class' in trainer_params:
        trainer_kwargs['processing_class'] = tokenizer
    else:
        trainer_kwargs['tokenizer'] = tokenizer

    return SFTTrainer(**trainer_kwargs)


def evaluate_trained_model(trainer, rows, tokenizer=None, max_new_tokens=160,
                            num_beams=1, batch_size=1, teacher_forcing=True):
    """Evaluasi akhir model terlatih pada baris eval (dipakai setelah training)."""
    tokenizer = tokenizer or getattr(trainer, 'processing_class', None) \
        or getattr(trainer, 'tokenizer', None)
    model = trainer.model
    answers = generate_answers(model, tokenizer, rows, max_new_tokens=max_new_tokens,
                                num_beams=num_beams, batch_size=batch_size)
    items = [{
        'reference': next((m['content'] for m in (r.get('messages') or [])
                           if m.get('role') == 'assistant'), ''),
        'prediction': ans,
        'kunci_fakta': r.get('kunci_fakta'),
        'expect_refusal': bool(r.get('refusal')),
    } for r, ans in zip(rows, answers)]
    report = summarize_generation(items)
    if teacher_forcing:
        tf = teacher_forced_accuracy(model, tokenizer, rows)
        report.update({k: v for k, v in tf.items() if v is not None})
    report['quality_score'] = quality_score(report)
    return report, items


# ------------------------------------------------------------------ folds ----

def make_folds(rows, n_splits=5, seed=42):
    """Bagi baris dataset menjadi lipatan K yang seimbang (stratified).

    Stratifikasi memakai label penolakan supaya tiap lipatan punya rasio
    soal negatif yang sama, sehingga metrik guardrail bisa dibandingkan
    antar lipatan.
    """
    n_splits = max(2, min(n_splits, len(rows)))
    labels = [1 if r.get('refusal') else 0 for r in rows]
    try:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(list(tr), list(va)) for tr, va in skf.split(rows, labels)]
    except Exception:
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        size = len(idx) // n_splits
        folds = []
        for i in range(n_splits):
            va = idx[i * size:(i + 1) * size] if i < n_splits - 1 else idx[i * size:]
            tr = [j for j in idx if j not in set(va)]
            folds.append((tr, va))
        return folds


def copy_dir(src, dst):
    """Salin folder (dipakai saat menyimpan model terbaik ke Drive)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def safe_exp(loss):
    """Perplexity tanpa overflow."""
    try:
        return math.exp(float(loss))
    except Exception:
        return float('inf')
