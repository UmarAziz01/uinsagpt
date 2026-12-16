"""Penyusun prompt ChatML untuk Qwen2.5.

Blueprint Tahap 3: konteks dokumen diberi penomoran beserta URL sumber,
lalu pertanyaan. Format ini dipakai identik saat training (notebook 02) dan
saat inferensi (app.py), supaya model melihat pola yang sama.
"""

from . import config as C


def format_context(chunks, max_chars: int = None) -> str:
    """Susun blok 'Konteks Dokumen' dari daftar chunk hasil retrieval."""
    max_chars = C.MAX_CTX_CHARS if max_chars is None else max_chars
    blocks = []
    for i, c in enumerate(chunks, start=1):
        batas = max_chars
        if isinstance(c, dict):
            text = c.get('text') or c.get('teks') or ''
            url = c.get('url') or c.get('sumber_url') or ''
            title = c.get('title') or ''
            # Chunk boleh punya batas sendiri (blok fakta inti lebih panjang
            # daripada chunk retrieval biasa).
            batas = c.get('max_chars') or max_chars
        else:
            text, url, title = str(c), '', ''
        text = ' '.join(str(text).split())[:batas]
        head = '[%d] (Sumber: %s)' % (i, url or 'dokumen resmi UINSA')
        if title:
            head += ' Judul: %s' % title
        blocks.append('%s %s' % (head, text))
    return '\n\n'.join(blocks)


def build_user_message(question: str, chunks, max_chars: int = None) -> str:
    """Isi pesan user: konteks dokumen + pertanyaan."""
    return ('Konteks Dokumen:\n%s\n\nPertanyaan: %s'
            % (format_context(chunks, max_chars=max_chars), question))


def build_messages(question: str, chunks, system_prompt: str = None):
    """Daftar pesan ChatML lengkap (system, user, assistant-placeholder)."""
    system_prompt = C.SYSTEM_PROMPT if system_prompt is None else system_prompt
    return [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': build_user_message(question, chunks)},
    ]


def apply_chat_template(tokenizer, question: str, chunks, system_prompt: str = None,
                         add_generation_prompt: bool = True) -> str:
    """Render prompt ChatML final memakai template tokenizer model."""
    messages = build_messages(question, chunks, system_prompt=system_prompt)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def extract_source_urls(chunks) -> list:
    """URL sumber dari chunk retrieved (untuk rujukan di akhir jawaban)."""
    urls = []
    for c in chunks:
        url = (c.get('url') or c.get('sumber_url') or '') if isinstance(c, dict) else ''
        if url and url not in urls:
            urls.append(url)
    return urls


def is_refusal(answer: str) -> bool:
    """Deteksi jawaban penolakan agar bisa dihitung pada evaluasi."""
    a = ' '.join(str(answer).lower().split())
    return C.REFUSAL_MARKER.lower() in a or a.startswith('maaf, informasi')
