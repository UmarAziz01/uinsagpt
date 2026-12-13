"""Generator jawaban: Qwen2.5-3B-Instruct + adapter LoRA (blueprint Tahap 4).

Model dimuat malas (lazy) supaya proses import modul tetap ringan, dan
memakai bitsandbytes 4-bit bila tersedia di GPU (Colab). Di CPU, model
dipakai dalam bf16/fp32 tanpa kuantisasi.
"""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config as C
from .prompt_template import apply_chat_template, extract_source_urls


def _gpu_dtype(device):
    """Tipe data untuk GPU.

    bfloat16 hanya bisa dipakai di GPU compute capability >= 8.0 (A100, 3090).
    Tesla T4 (sm_75) tidak mendukungnya dan akan gagal dengan:
    "gemm input type at::BFloat16 and output type float is only supported for
    CUDA devices with compute capability 8.0 or higher". Di sana pakai fp16.
    """
    if device != 'cuda':
        return torch.float32
    try:
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def _paksa_dtype(device):
    """Tipe data sesuai environment UINSAGPT_DTYPE, atau otomatis.

    Di CPU, bf16 jauh lebih hemat RAM (6,2 GB vs 12,4 GB untuk 3B) dan pada
    Xeon Cascade Lake sama cepatnya dengan fp32.
    """
    pilihan = os.environ.get(C.DTYPE_ENV, '').strip().lower()
    if pilihan in ('bf16', 'bfloat16'):
        return torch.bfloat16
    if pilihan in ('fp16', 'float16'):
        return torch.float16
    if pilihan in ('fp32', 'float32'):
        return torch.float32
    return _gpu_dtype(device)


def _transformers_v5() -> bool:
    """True bila transformers versi 5 (nama argumen dtype, bukan torch_dtype)."""
    try:
        import transformers

        major = int(str(transformers.__version__).split('.')[0])
        return major >= 5
    except Exception:
        return False


class Generator:
    """Pembungkus Qwen2.5 + LoRA untuk menjawab dari konteks dokumen."""

    def __init__(self, base_model=None, lora_dir=None, device=None,
                 load_4bit=False, dtype=None):
        self.base_model = base_model or C.BASE_MODEL
        self.lora_dir = lora_dir if lora_dir is not None else C.LORA_DIR
        self.device = device or C.device()
        self.load_4bit = load_4bit and self.device == 'cuda'
        self.dtype = dtype
        self.tok = None
        self.model = None
        self.has_lora = False

    # ------------------------------------------------------------------ load
    def load(self):
        """Muat tokenizer dan model (sekali saja, lalu dipakai berulang)."""
        if self.model is not None:
            return self
        self.tok = AutoTokenizer.from_pretrained(self.base_model)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # Padding kiri: semua baris batch punya panjang prompt sama, sehingga
        # potongan jawaban (setelah prompt) bisa diambil dengan satu indeks.
        self.tok.padding_side = 'left'
        kwargs = {'device_map': self.device if self.device == 'cuda' else None}
        # transformers 5.x mengganti nama argumen torch_dtype menjadi dtype.
        dtype_key = 'dtype' if _transformers_v5() else 'torch_dtype'
        gpu_dtype = _paksa_dtype(self.device)
        if self.load_4bit:
            from transformers import BitsAndBytesConfig

            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=gpu_dtype,
                bnb_4bit_use_double_quant=True,
            )
            kwargs[dtype_key] = gpu_dtype
        else:
            kwargs[dtype_key] = self.dtype or gpu_dtype
        self.model = AutoModelForCausalLM.from_pretrained(self.base_model, **kwargs)
        if self.device != 'cuda':
            self.model.to(self.device)

        lora_path = str(self.lora_dir) if self.lora_dir else ''
        if lora_path and os.path.isdir(lora_path) and os.path.exists(
                os.path.join(lora_path, 'adapter_config.json')):
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model.eval()
            self.has_lora = True
        else:
            print('[generator] adapter LoRA tidak ditemukan di %s '
                  '(pakai model dasar). Latih dulu di Colab.' % lora_path)
        self.model.eval()
        return self

    # -------------------------------------------------------------- generate
    def _gen_kwargs(self, max_new_tokens, temperature, num_beams=4):
        pad_id = self.tok.pad_token_id
        if pad_id is None:
            pad_id = self.tok.eos_token_id
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kwargs.update(do_sample=False, num_beams=num_beams)
        return kwargs

    @torch.inference_mode()
    def generate(self, question: str, chunks, max_new_tokens: int = None,
                 temperature: float = 0.0, num_beams: int = None) -> str:
        """Jawab satu pertanyaan dari konteks hasil retrieval."""
        self.load()
        max_new_tokens = C.MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
        num_beams = C.NUM_BEAMS if num_beams is None else num_beams
        prompt = apply_chat_template(self.tok, question, chunks)
        enc = self.tok(prompt, return_tensors='pt', truncation=True,
                       max_length=C.MAX_PROMPT_TOKENS).to(self.model.device)
        out = self.model.generate(**enc, **self._gen_kwargs(max_new_tokens, temperature,
                                                            num_beams))
        text = self.tok.decode(out[0][enc['input_ids'].shape[-1]:],
                                skip_special_tokens=True)
        return text.strip()

    @torch.inference_mode()
    def generate_batch(self, questions, context_lists, batch_size: int = 4,
                       max_new_tokens: int = None, temperature: float = 0.0,
                       num_beams: int = None) -> list:
        """Jawab banyak pertanyaan (dipakai evaluasi batch).

        num_beams=1 memakai greedy decoding: memory jauh lebih kecil karena
        tidak ada beam search, berguna di GPU 16 GB maupun di CPU.
        """
        self.load()
        max_new_tokens = C.MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
        num_beams = C.NUM_BEAMS if num_beams is None else num_beams
        answers = []
        for i in range(0, len(questions), batch_size):
            qs = questions[i:i + batch_size]
            cxs = context_lists[i:i + batch_size]
            prompts = [apply_chat_template(self.tok, q, c) for q, c in zip(qs, cxs)]
            enc = self.tok(prompts, return_tensors='pt', padding=True, truncation=True,
                           max_length=C.MAX_PROMPT_TOKENS).to(self.model.device)
            out = self.model.generate(**enc, **self._gen_kwargs(max_new_tokens,
                                                                temperature,
                                                                num_beams=num_beams))
            prompt_len = enc['input_ids'].shape[-1]
            for r in range(len(qs)):
                text = self.tok.decode(out[r][prompt_len:], skip_special_tokens=True)
                answers.append(text.strip())
        return answers


def format_answer(answer: str, chunks=None) -> str:
    """Rapi jawaban: rapikan spasi, jadi huruf kapital di awal kalimat.

    Model Qwen sudah menghasilkan kapital yang benar, tetapi setelah
    fine-tuning dengan konteks berbahasa Indonesia jawaban kadang keluar
    seluruhnya huruf kecil.
    """
    t = ' '.join(str(answer).split())
    if not t:
        return t
    out, start = [], True
    for ch in t:
        if start and ch.isalpha():
            out.append(ch.upper())
            start = False
        else:
            out.append(ch)
            if ch in '.!?:':
                start = True
    t = ''.join(out)
    if chunks:
        urls = extract_source_urls(chunks)
        if urls and 'http' not in t:
            t += '\n\nSumber: ' + ', '.join(urls[:3])
    return t
